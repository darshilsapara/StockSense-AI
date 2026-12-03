import json
import joblib
import pandas as pd

from src.features.feature_engineering import create_features
from src.models.regression import get_regression_models
from src.models.classification import get_classification_models
from src.evaluation.metrics import regression_metrics, classification_metrics
from src.utils.config import (
    FEATURE_DATA_PATH, REGRESSION_ARTIFACT_DIR, CLASSIFICATION_ARTIFACT_DIR,
    TARGET_REGRESSION, TARGET_CLASSIFICATION, RANDOM_STATE
)


def chronological_split(df):
    n = len(df)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    # Each row's target is the next session's close; purge boundary rows so
    # training labels never reach into the following evaluation period.
    train = df.iloc[:train_end - 1].copy()
    validation = df.iloc[train_end:validation_end - 1].copy()
    test = df.iloc[validation_end:].copy()

    return train, validation, test


def train_all_models():
    df, feature_columns = create_features()
    labelled_df = df.dropna(
        subset=[TARGET_REGRESSION, TARGET_CLASSIFICATION]
    ).copy()
    labelled_df[TARGET_CLASSIFICATION] = labelled_df[TARGET_CLASSIFICATION].astype(int)
    train, validation, test = chronological_split(labelled_df)

    X_train = train[feature_columns]
    X_val = validation[feature_columns]
    X_test = test[feature_columns]

    y_train_reg = train[TARGET_REGRESSION]
    y_val_reg = validation[TARGET_REGRESSION]
    y_test_reg = test[TARGET_REGRESSION]

    y_train_cls = train[TARGET_CLASSIFICATION]
    y_val_cls = validation[TARGET_CLASSIFICATION]
    y_test_cls = test[TARGET_CLASSIFICATION]

    print("\nDate ranges:")
    print("Train:", train["Date"].min().date(), "to", train["Date"].max().date())
    print("Validation:", validation["Date"].min().date(), "to", validation["Date"].max().date())
    print("Test:", test["Date"].min().date(), "to", test["Date"].max().date())

    regression_models = get_regression_models(RANDOM_STATE)
    classification_models = get_classification_models(RANDOM_STATE)

    regression_validation = {}
    classification_validation = {}

    for name, model in regression_models.items():
        model.fit(X_train, y_train_reg)
        predictions = model.predict(X_val)
        regression_validation[name] = regression_metrics(y_val_reg, predictions)
        print(f"\nRegression validation - {name}: {regression_validation[name]}")

    for name, model in classification_models.items():
        model.fit(X_train, y_train_cls)
        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]
        classification_validation[name] = classification_metrics(
            y_val_cls, predictions, probabilities
        )
        print(f"\nClassification validation - {name}: {classification_validation[name]}")

    best_regression_name = min(
        regression_validation, key=lambda name: regression_validation[name]["MAE"]
    )
    best_classification_name = max(
        classification_validation, key=lambda name: classification_validation[name]["F1"]
    )

    # Refit on train + validation only after choosing models using validation.
    train_validation = pd.concat([train, validation], ignore_index=True)
    X_train_validation = train_validation[feature_columns]

    best_regression = regression_models[best_regression_name]
    best_regression.fit(X_train_validation, train_validation[TARGET_REGRESSION])

    best_classification = classification_models[best_classification_name]
    best_classification.fit(
        X_train_validation, train_validation[TARGET_CLASSIFICATION]
    )

    # Final one-time evaluation on the untouched chronological test set.
    regression_test = regression_metrics(
        y_test_reg, best_regression.predict(X_test)
    )

    # Simple persistence baseline: assume the next close equals today's close.
    naive_baseline_test = regression_metrics(
        y_test_reg, test["Close"].to_numpy()
    )
    cls_predictions = best_classification.predict(X_test)
    cls_probabilities = best_classification.predict_proba(X_test)[:, 1]
    classification_test = classification_metrics(
        y_test_cls, cls_predictions, cls_probabilities
    )

    REGRESSION_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_regression, REGRESSION_ARTIFACT_DIR / "best_regression.joblib")
    joblib.dump(best_classification, CLASSIFICATION_ARTIFACT_DIR / "best_classification.joblib")

    metadata = {
        "regression_model": best_regression_name,
        "classification_model": best_classification_name,
        "feature_columns": feature_columns,
        "last_training_date": str(train_validation["Date"].max().date()),
        "test_start_date": str(test["Date"].min().date()),
        "test_end_date": str(test["Date"].max().date()),
        "regression_test_metrics": regression_test,
        "naive_previous_close_baseline": naive_baseline_test,
        "classification_test_metrics": classification_test,
    }

    with open(REGRESSION_ARTIFACT_DIR / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    with open(CLASSIFICATION_ARTIFACT_DIR / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n========== BEST MODELS ==========")
    print("Best regression model:", best_regression_name)
    print("Best classification model:", best_classification_name)
    print("\nFinal regression test metrics:", regression_test)
    print("\nNaive previous-close baseline:", naive_baseline_test)
    print("\nFinal classification test metrics:", classification_test)
    print("\nSaved trained models in models_artifacts/")

    return metadata


if __name__ == "__main__":
    train_all_models()
