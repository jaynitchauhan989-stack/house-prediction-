"""Page 6: About ESTATELY — Architecture, Methodology & Attribution."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import DATASET_METADATA
from src.ui_components import render_kpi_card, render_page_header, render_section_heading


def render_about_project(eval_data: dict[str, Any]) -> None:
    """Render Page 6 — ESTATELY About Project."""
    render_page_header(
        "DOCUMENTATION",
        "About ESTATELY",
        "Architecture, dataset provenance, preprocessing safeguards, Machine Learning methodology, and limitations.",
    )

    summary = eval_data["dataset_summary"]
    split_cfg = eval_data["split_config"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dataset Records", f"{summary['raw_rows']:,}", "Verified historical homes")
    with k2:
        render_kpi_card("Modeling Features", f"{split_cfg['feature_count']}", "Excluded ID & post-sale cols")
    with k3:
        render_kpi_card("Train / Test Split", f"{split_cfg['train_rows']} / {split_cfg['test_rows']}", f"random_state={split_cfg['random_state']}")
    with k4:
        render_kpi_card("Champion Model", eval_data["best_model_name"], "Selected via 5-fold CV", highlight=True)

    tab_overview, tab_ml, tab_limits = st.tabs(
        ["Overview & Dataset", "Preprocessing & ML Pipeline", "Architecture, Limitations & Run Guide"]
    )

    with tab_overview:
        render_section_heading("PROJECT SCOPE", "About ESTATELY & Problem Statement")
        st.write(
            "**ESTATELY — Smart House Price Prediction System** is an academic Machine Learning web platform designed to "
            "estimate residential property values transparently from structural, spatial, and condition characteristics. "
            "Because dozens of property attributes interact non-linearly, manual heuristics often miss location or quality premiums. "
            "ESTATELY unifies automated preprocessing, multi-model cross-validation, interactive market analytics, and session-persistent valuation."
        )
        st.markdown(
            """
            **Project Objectives:**
            - Analyze genuine residential housing transactions (`data/train.csv`) without synthetic data fabrication.
            - Engineer a leakage-free Scikit-learn `ColumnTransformer` and `Pipeline` architecture.
            - Benchmark baseline, linear, tree, and boosting regression algorithms via 5-fold cross-validation.
            - Present predictions, model diagnostics, and historical insights in a refined real-estate SaaS interface.
            """
        )

        render_section_heading("DATA PROVENANCE", "Dataset Description, Source & Attribution")
        st.json(DATASET_METADATA)
        st.write(
            f"- **Raw Shape:** {summary['raw_rows']:,} residential properties × {summary['raw_columns']} columns (`data/train.csv`, delimiter `'{summary['delimiter']}'`).\n"
            f"- **Target Variable:** `SalePrice` in USD (`$34,900` to `$755,000`, median `$163,000`).\n"
            f"- **Excluded Columns:** `{', '.join(summary['excluded_columns'])}` (`Id` is an index; `MoSold`, `YrSold`, `SaleType`, `SaleCondition` are transaction-closing metadata only known when sold)."
        )

    with tab_ml:
        render_section_heading("DATA ENGINEERING", "Leakage-Free Preprocessing & Feature Handling")
        st.markdown(
            """
            - **Zero-Leakage Splitting:** The 1,460 records are partitioned into 80% training (`1,168` rows) and 20% held-out testing (`292` rows) with `random_state=42` *before* fitting any imputer, scaler, or encoder.
            - **Numeric Features (`33` columns):** `SimpleImputer(strategy="median")` + `StandardScaler()`.
            - **Structural-Absence Categorical Features (`15` columns):** `SimpleImputer(strategy="constant", fill_value="None")` for features where `NA` in `data_description.txt` indicates absence (e.g., `PoolQC`, `Alley`, `GarageType`, `BsmtQual`, `FireplaceQu`, `Fence`).
            - **Standard Categorical Features (`27` columns):** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", min_frequency=5)` to stabilize rare categories across CV folds.
            - **Target Transformation Check:** Evaluated `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`; raw-scale `Gradient Boosting Regressor` achieved lower CV RMSE ($26,191 vs $26,696) and higher Test R² (0.9074 vs 0.8976).
            """
        )

        render_section_heading("ALGORITHMS & EVALUATION", "Models Compared & Selection Protocol")
        st.markdown(
            """
            - **Models Evaluated:** Dummy Regressor (median baseline), Linear Regression, Ridge Regression (`alpha=15.0`), Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor, Gradient Boosting (Log-Target), and Extra Trees Regressor.
            - **Model Selection:** Ranked exclusively by 5-fold cross-validation RMSE on the training split to prevent test-set leakage.
            - **Evaluation Metrics:** Mean Absolute Error (`MAE`), Mean Squared Error (`MSE`), Root Mean Squared Error (`RMSE`), Coefficient of Determination (`R²`), and Mean Absolute Percentage Error (`MAPE`).
            """
        )

    with tab_limits:
        render_section_heading("SYSTEM ARCHITECTURE", "Technology Stack & Modular Structure")
        st.markdown(
            """
            - **Frontend & UI:** Streamlit (`app.py`, `assets/style.css`, `src/ui_components.py`, `src/pages/`), Plotly.
            - **Data & ML Backend:** Python 3.12, Pandas, NumPy, Scikit-learn, Joblib (`src/data_loader.py`, `src/preprocessing.py`, `src/train.py`, `src/predictor.py`).
            - **Reporting & Testing:** Matplotlib, Seaborn, ReportLab (`Project_Report.pdf`), Pytest (`tests/`).
            """
        )

        render_section_heading("LIMITATIONS & FUTURE SCOPE", "Important Constraints")
        st.markdown(
            """
            - **Temporal & Geographic Scope:** Trained on 2006–2010 Ames, Iowa residential transactions; estimates do not reflect modern inflation, regional markets outside Ames, or recent mortgage-rate regimes.
            - **Not an Appraisal:** Predictions are statistical estimates from historical attributes and cannot replace licensed property inspections or formal appraisals.
            - **Future Improvements:** Adding macro interest-rate indices, geospatial parcel proximity features, automated retraining hooks, and calibrated conformal prediction intervals.
            """
        )

        render_section_heading("LOCAL EXECUTION", "Commands to Reproduce Training, Tests & App")
        st.code(
            "pip install -r requirements.txt\n"
            "python -m src.train\n"
            "pytest -v\n"
            "streamlit run app.py",
            language="bash",
        )
