# ESTATELY — Smart House Price Prediction System

An end-to-end supervised Machine Learning web application that estimates residential property selling prices from real historical housing transactions (**Ames Housing Dataset**, 1,460 records × 81 columns, USD).

---

## Mandatory Submission Artifacts

| Deliverable | File(s) | Description |
| :--- | :--- | :--- |
| **1. Code File** | `app.py`, `src/` | Complete modular Python source code & six-page Streamlit UI |
| **2. Dataset** | `data/train.csv`, `data/data_description.txt` | Ames Housing dataset (1,460 × 81) & official feature guide |
| **3. Requirements** | `requirements.txt` | All required Python dependencies |
| **4. Project Report** | `Project_Report.pdf` | Academic PDF report with project overview, genuine metrics, EDA/ML charts & UI screenshot |

---

## Key Features & Pages

1. **Home Dashboard:** Editorial hero section with offline local architectural asset, real dataset KPIs (`1,460` properties, `$180,921` mean, `$163,000` median, `$34,900` min, `$755,000` max), market snapshot charts, and latest session valuation summary.
2. **Price Prediction Studio:** Structured input form using genuine Ames Housing columns (Property Overview, Location & Lot Context, Property Features & Quality), model selector, real-time ML valuation card, market percentile gauge, plain-English interpretation, `.txt` summary download, and session prediction history with CSV export and two-step clear confirmation.
3. **Property Explorer:** Dynamic multi-filter exploration (Price, Bedrooms, Bathrooms, Living Area, Year Built, Neighborhoods), live-updating charts, and **My Property vs Historical Market** benchmark comparison.
4. **Market Insights:** Accessible visual analysis of property size tiers, bedroom/bathroom combinations, age profiles, all 25 Ames neighborhoods, and permutation feature importance (with correlation vs causation notes).
5. **Model Performance:** Genuine 5-fold cross-validation and held-out test metrics across 8 regression models, actual vs predicted scatter plot, residual error distribution, fold stability, and feature/permutation importance.
6. **About Project:** Architecture, dataset provenance & license, zero-leakage preprocessing methodology, limitations, and run instructions.

---

## Model Evaluation Summary (Held-Out 20% Test Split, n = 292)

| Algorithm | 5-Fold CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Gradient Boosting Regressor (Winner)** | **$26,191** | **0.8799** | **$16,096** | **$26,657** | **0.9074** |
| Gradient Boosting (Log-Target) | $26,696 | 0.8772 | $16,089 | $28,024 | 0.8976 |
| Random Forest Regressor | $29,734 | 0.8490 | $17,162 | $28,868 | 0.8913 |
| Extra Trees Regressor | $30,114 | 0.8465 | $17,898 | $29,289 | 0.8882 |
| Ridge Regression | $31,782 | 0.8264 | $19,359 | $31,442 | 0.8711 |
| Linear Regression | $34,966 | 0.7921 | $21,063 | $32,349 | 0.8636 |
| Decision Tree Regressor | $38,103 | 0.7548 | $26,004 | $42,606 | 0.7633 |
| Dummy Regressor (Baseline) | $78,860 | -0.0459 | $59,568 | $88,667 | -0.0250 |

---

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m src.chart_generator
python -m src.report_generator
pytest -v
streamlit run app.py
```

---

## Dataset Attribution & Disclaimer

- **Source:** Dean De Cock (2011), *"Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project"*, Journal of Statistics Education, Vol. 19, No. 3; OpenML `house_prices` (`data_id=42165`).
- **Disclaimer:** All predictions are statistical estimates derived from 2006–2010 historical transactions and are not certified real-estate appraisals or guaranteed selling prices.
