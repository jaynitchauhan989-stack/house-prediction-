"""Tests for persisted Joblib models and genuine evaluation_results.json artifacts."""

from src.config import BEST_MODEL_PATH, EVALUATION_RESULTS_PATH
from src.predictor import load_best_model, load_evaluation_results


def test_persisted_artifacts_exist_and_match_cv_selection():
    assert BEST_MODEL_PATH.exists()
    assert EVALUATION_RESULTS_PATH.exists()

    eval_data = load_evaluation_results(EVALUATION_RESULTS_PATH)
    models = eval_data["models"]

    expected_models = {
        "Dummy Regressor",
        "Linear Regression",
        "Ridge Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
        "Gradient Boosting (Log-Target)",
        "Extra Trees Regressor",
    }
    assert expected_models.issubset(set(models.keys()))

    # Verify best_model_name truly corresponds to the lowest 5-fold CV RMSE
    best_by_cv = min(models.keys(), key=lambda m: models[m]["cv_metrics"]["rmse_mean"])
    assert eval_data["best_model_name"] == best_by_cv

    # Verify held-out prediction vector lengths match 20% test split (292 records)
    best_info = models[best_by_cv]
    assert len(best_info["test_actual"]) == 292
    assert len(best_info["test_predictions"]) == 292
    assert len(best_info["test_residuals"]) == 292
    assert best_info["test_metrics"]["r2"] > 0.80
    assert len(best_info["permutation_importance"]) >= 5

    loaded_model = load_best_model(BEST_MODEL_PATH)
    assert hasattr(loaded_model, "predict")
