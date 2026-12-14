import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier

from config import (
    MODEL_DIR, REPORT_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES
)
from data_utils import load_dataset, prepare_xy


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def calculate_metrics(y_true, predictions, probabilities):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(y_true, probabilities),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = prepare_xy(df)

    print("Dataset shape:", df.shape)
    print("\nTarget distribution (0 = no failure, 1 = failure):")
    print(y.value_counts().sort_index())
    print("\nFailure rate: {:.2f}%".format(y.mean() * 100))

    # First reserve an untouched test set (20%).
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    # Split the remaining 80% into 60% training and 20% validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25,
        random_state=42, stratify=y_train_val
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / max(positive_count, 1)

    candidate_models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42, n_jobs=-1
        ),
    }

    # Compare candidate models on validation data, not the final test set.
    validation_rows = []
    fitted_candidates = {}

    for name, estimator in candidate_models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        val_predictions = pipeline.predict(X_val)
        val_probabilities = pipeline.predict_proba(X_val)[:, 1]
        metrics = calculate_metrics(y_val, val_predictions, val_probabilities)
        validation_rows.append({"Model": name, **metrics})
        fitted_candidates[name] = pipeline

        print(f"\n{name} validation metrics:")
        print(pd.Series(metrics).to_string())

    validation_df = pd.DataFrame(validation_rows).sort_values(
        by="Recall", ascending=False
    )
    validation_df.to_csv(REPORT_DIR / "validation_model_comparison.csv", index=False)
    best_name = validation_df.iloc[0]["Model"]
    print(f"\nSelected using validation recall: {best_name}")

    # Refit the selected model on train + validation data.
    best_estimator = candidate_models[best_name]
    final_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", best_estimator),
    ])
    final_pipeline.fit(X_train_val, y_train_val)

    # Evaluate exactly once on the held-out test set.
    test_predictions = final_pipeline.predict(X_test)
    test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_predictions, test_probabilities)

    print("\nFinal held-out test metrics:")
    print(pd.Series(test_metrics).to_string())
    print("\nTest classification report:")
    print(classification_report(y_test, test_predictions, zero_division=0))

    pd.DataFrame([{"Model": best_name, **test_metrics}]).to_csv(
        REPORT_DIR / "final_test_metrics.csv", index=False
    )

    cm = confusion_matrix(y_test, test_predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No failure", "Failure"],
        yticklabels=["No failure", "Failure"],
    )
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"{best_name} – Held-out Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "final_confusion_matrix.png", dpi=160)
    plt.close()

    bundle = {
        "pipeline": final_pipeline,
        "model_name": best_name,
        "features": FEATURES,
        "threshold": 0.50,
        "test_metrics": test_metrics,
    }
    joblib.dump(bundle, MODEL_DIR / "predictive_maintenance_model.joblib")

    print("\nSaved model:", MODEL_DIR / "predictive_maintenance_model.joblib")
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
