import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)

from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FEATURES = [
    "total_orders",
    "avg_review",
    "avg_delivery_days",
    "avg_price",
    "avg_freight",
    "unique_categories",
    "seller_tenure_days"
]


TARGET = "high_risk"


def train_model():

    print("=" * 60)
    print("Training Seller Risk Model...")
    print("=" * 60)

    seller_features = pd.read_csv(
        PROCESSED_DIR / "seller_features.csv"
    )

    X = seller_features[FEATURES]

    y = seller_features[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scale_pos_weight = (
        y_train.value_counts()[0]
        /
        y_train.value_counts()[1]
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    auc = roc_auc_score(
        y_test,
        y_prob
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC AUC  : {auc:.4f}")

    print("\nClassification Report\n")

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    joblib.dump(
        model,
        MODEL_DIR / "seller_risk_model.pkl"
    )

    print("\nModel Saved Successfully")

    return model, X_test


if __name__ == "__main__":

    train_model()