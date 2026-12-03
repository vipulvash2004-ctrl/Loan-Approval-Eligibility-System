"""
Loan Approval Eligibility System - model training
Run: python train_model.py --data data/train.csv
"""
import argparse
import json
import os
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

warnings.filterwarnings("ignore", category=FutureWarning)

def find_target(frame):
    for candidate in ["Loan_Status", "loan_status", "target", "Target"]:
        if candidate in frame.columns:
            return candidate
    raise ValueError(
        "Target column not found. Expected Loan_Status, loan_status, target, or Target."
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Dataset not found: {args.data}")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv(args.data)
    print("\\nDATA OVERVIEW")
    print("Shape:", df.shape)
    print(df.head())
    print("\\nMissing values:\\n", df.isna().sum())

    target = find_target(df)
    df = df.drop_duplicates().dropna(subset=[target]).copy()
    id_cols = [c for c in df.columns if c.lower() in ["loan_id", "id", "application_id"]]
    X = df.drop(columns=[target] + id_cols)
    y = df[target].astype(str).str.strip()

    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("The target must contain at least two classes.")
    stratify = y if counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state,
        stratify=stratify
    )

    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X_train.columns if c not in numeric_features]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    models = {
        "SVM": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", SVC(class_weight="balanced"))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=300, random_state=args.random_state,
                class_weight="balanced"
            ))
        ])
    }

    classes = sorted(y.unique().tolist())
    positive_label = "Y" if "Y" in classes else classes[-1]
    results = []
    best_name, best_model, best_f1 = None, None, -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, pos_label=positive_label, zero_division=0),
            "Recall": recall_score(y_test, predictions, pos_label=positive_label, zero_division=0),
            "F1-Score": f1_score(y_test, predictions, pos_label=positive_label, zero_division=0)
        }
        results.append(metrics)
        print(f"\\n{name}\\n", classification_report(y_test, predictions, zero_division=0))
        print("Confusion matrix:\\n", confusion_matrix(y_test, predictions, labels=classes))

        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions, labels=classes, display_labels=classes,
            xticks_rotation="vertical"
        )
        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()
        plt.savefig(f"outputs/{name.lower().replace(' ', '_')}_confusion_matrix.png")
        plt.close()

        if metrics["F1-Score"] > best_f1:
            best_name, best_model, best_f1 = name, model, metrics["F1-Score"]

    comparison = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    comparison.to_csv("outputs/model_comparison.csv", index=False)
    print("\\nMODEL COMPARISON\\n", comparison)
    print("\\nSelected model:", best_name)

    joblib.dump(best_model, "models/loan_eligibility_model.joblib")

    feature_schema = []
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            feature_schema.append({
                "name": col, "type": "number",
                "default": float(values.median()) if not values.empty else 0.0,
                "min": float(values.min()) if not values.empty else 0.0,
                "max": float(values.max()) if not values.empty else 100.0
            })
        else:
            vals = sorted(series.dropna().astype(str).unique().tolist())
            feature_schema.append({
                "name": col, "type": "category",
                "options": vals or ["Unknown"], "default": vals[0] if vals else "Unknown"
            })

    metadata = {
        "target_column": target,
        "classes": classes,
        "positive_label_for_metrics": positive_label,
        "selected_model": best_name,
        "features": feature_schema,
        "dataset_rows_after_cleaning": int(len(df)),
        "feature_columns": X.columns.tolist()
    }
    with open("models/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\\nSaved model, metadata, comparison CSV and confusion matrices.")

if __name__ == "__main__":
    main()
