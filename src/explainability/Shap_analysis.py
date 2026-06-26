import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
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


def generate_shap():

    print("=" * 60)
    print("Generating SHAP Analysis...")
    print("=" * 60)

    df = pd.read_csv(
        PROCESSED_DIR / "seller_features.csv"
    )

    X = df[FEATURES]

    model = joblib.load(
        MODEL_DIR / "seller_risk_model.pkl"
    )

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X)

    plt.figure()

    shap.summary_plot(
        shap_values,
        X,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    plt.figure()

    shap.summary_plot(
        shap_values,
        X,
        plot_type="bar",
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=X.iloc[0],
            feature_names=X.columns
        ),
        show=False
    )

    plt.savefig(
        OUTPUT_DIR / "waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP plots saved successfully.")

    return shap_values


if __name__ == "__main__":

    generate_shap()