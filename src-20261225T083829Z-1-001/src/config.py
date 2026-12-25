"""Configuration constants and feature metadata for the House Price Prediction System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
TEST_CSV_PATH = DATA_DIR / "test.csv"
DATA_DESCRIPTION_PATH = DATA_DIR / "data_description.txt"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
PDF_REPORT_PATH = PROJECT_ROOT / "Project_Report.pdf"

TARGET_CANDIDATES = ["SalePrice", "price", "selling_price", "house_price", "Price"]
DEFAULT_TARGET_COL = "SalePrice"

# Id is a record identifier; MoSold, YrSold, SaleType, SaleCondition are sale-transaction
# metadata known only when a sale closes, so excluding them avoids post-sale leakage.
ID_COLUMNS = ["Id"]
POST_SALE_COLUMNS = ["MoSold", "YrSold", "SaleType", "SaleCondition"]
EXCLUDED_FEATURE_COLUMNS = ID_COLUMNS + POST_SALE_COLUMNS

# Structural columns where NA in data_description.txt means "feature absent", not unknown.
ABSENCE_CATEGORICAL_COLUMNS = [
    "Alley",
    "MasVnrType",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
]

# Nominal integer codes that represent property categories rather than continuous quantities.
NOMINAL_NUMERIC_AS_CATEGORY = ["MSSubClass"]

CURRENCY_SYMBOL = "$"
CURRENCY_CODE = "USD"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

DATASET_METADATA = {
    "name": "Ames Housing Dataset (house_prices)",
    "source": "OpenML (data_id=42165) / Kaggle House Prices: Advanced Regression Techniques",
    "original_author": "Dean De Cock (2011), Truman State University — Journal of Statistics Education, Vol. 19, No. 3",
    "url": "https://www.openml.org/d/42165",
    "kaggle_url": "https://www.kaggle.com/c/house-prices-advanced-regression-techniques/overview",
    "license": "Public educational & benchmarking dataset (OpenML licence: NA; attribute Dean De Cock, 2011)",
    "currency": "USD ($)",
    "location": "Ames, Iowa, USA (2006–2010 residential property sales)",
}

NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT & Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "NAmes": "North Ames",
    "NoRidge": "Northridge",
    "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames",
    "OldTown": "Old Town",
    "SWISU": "South & West of ISU",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "Timber": "Timberland",
    "Veenker": "Veenker",
}

HOUSE_STYLE_LABELS = {
    "1Story": "1 Story",
    "1.5Fin": "1.5 Story (Finished 2nd Level)",
    "1.5Unf": "1.5 Story (Unfinished 2nd Level)",
    "2Story": "2 Story",
    "2.5Fin": "2.5 Story (Finished 2nd Level)",
    "2.5Unf": "2.5 Story (Unfinished 2nd Level)",
    "SFoyer": "Split Foyer",
    "SLvl": "Split Level",
}

MS_ZONING_LABELS = {
    "RL": "RL — Residential Low Density",
    "RM": "RM — Residential Medium Density",
    "FV": "FV — Floating Village Residential",
    "RH": "RH — Residential High Density",
    "C (all)": "C (all) — Commercial",
}

BLDG_TYPE_LABELS = {
    "1Fam": "1Fam — Single-Family Detached",
    "TwnhsE": "TwnhsE — Townhouse End Unit",
    "Twnhs": "Twnhs — Townhouse Inside Unit",
    "Duplex": "Duplex — Duplex",
    "2fmCon": "2fmCon — Two-Family Conversion",
}

QUALITY_CODE_LABELS = {
    "Ex": "Ex — Excellent",
    "Gd": "Gd — Good",
    "TA": "TA — Typical / Average",
    "Fa": "Fa — Fair",
    "Po": "Po — Poor",
    "None": "None — Not Present",
}

GARAGE_TYPE_LABELS = {
    "Attchd": "Attchd — Attached to Home",
    "Detchd": "Detchd — Detached",
    "BuiltIn": "BuiltIn — Built-In",
    "Basment": "Basment — Basement Garage",
    "CarPort": "CarPort — Carport",
    "2Types": "2Types — Multiple Garage Types",
    "None": "None — No Garage",
}

CONDITION1_LABELS = {
    "Norm": "Norm — Normal Surroundings",
    "Feedr": "Feedr — Feeder Street",
    "Artery": "Artery — Arterial Street",
    "RRAn": "RRAn — Adjacent N-S Railroad",
    "PosN": "PosN — Near Park / Greenbelt",
    "PosA": "PosA — Adjacent Park / Greenbelt",
    "RRAe": "RRAe — Adjacent E-W Railroad",
    "RRNn": "RRNn — Near N-S Railroad",
    "RRNe": "RRNe — Near E-W Railroad",
}

FEATURE_EXPLANATIONS = {
    "OverallQual": "Rates overall material and finish quality on a 1–10 scale; the single strongest statistical correlate with SalePrice (r = 0.79).",
    "GrLivArea": "Above-ground living area in square feet; larger living area strongly associates with higher property values (r = 0.71).",
    "GarageCars": "Number of vehicles the garage holds; properties with 2–3 car garages tend to command substantially higher prices (r = 0.64).",
    "GarageArea": "Total garage floor area in square feet; complements vehicle capacity (r = 0.62).",
    "TotalBsmtSF": "Total basement square footage; finished and spacious basements add substantial living utility (r = 0.61).",
    "1stFlrSF": "First-floor living square footage (r = 0.61).",
    "FullBath": "Full bathrooms above grade; closely tracks home size and modern floor plans (r = 0.56).",
    "YearBuilt": "Original construction year; newer homes generally incorporate modern layouts and building codes (r = 0.52).",
    "YearRemodAdd": "Year of last major remodel or addition (equals YearBuilt if unremodeled; r = 0.51).",
    "Neighborhood": "Physical neighborhood within Ames, Iowa; location captures school districts, lot maturity, and local demand.",
    "KitchenQual": "Kitchen finish quality rating (Ex, Gd, TA, Fa, Po); modernized kitchens show strong price premiums.",
    "ExterQual": "Exterior material quality rating (Ex, Gd, TA, Fa, Po).",
    "LotArea": "Total lot parcel size in square feet.",
    "BedroomAbvGr": "Bedrooms above ground level (excludes basement bedrooms).",
    "HouseStyle": "Architectural story configuration (1Story, 2Story, Split Level, etc.).",
}

METRIC_EXPLANATIONS = {
    "MAE": "Mean Absolute Error — the average dollar gap between predicted and actual prices. Lower is better.",
    "MSE": "Mean Squared Error — averages squared prediction errors in dollars², heavily penalizing large outliers. Lower is better.",
    "RMSE": "Root Mean Squared Error — square root of MSE, returning the error to dollars while penalizing large misses. Lower is better.",
    "R2": "R² Score (Coefficient of Determination) — proportion of price variance explained by the model (1.0 is ideal; 0.0 matches predicting the mean).",
    "MAPE": "Mean Absolute Percentage Error — average percentage gap relative to actual sale prices (valid here because all sale prices exceed $34,900). Lower is better.",
}
