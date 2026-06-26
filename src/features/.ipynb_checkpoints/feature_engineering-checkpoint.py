import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def create_seller_features():

    print("=" * 60)
    print("Creating Seller Features...")
    print("=" * 60)

    df = pd.read_csv(
        PROCESSED_DIR / "merged_data.csv",
        parse_dates=["order_purchase_timestamp"]
    )

    seller_features = (
        df.groupby("seller_id")
        .agg(
            total_orders=("order_id", "count"),
            delay_rate=("is_late", "mean"),
            avg_review=("review_score", "mean"),
            avg_delivery_days=("delivery_days", "mean"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
            unique_categories=("product_category_name", "nunique")
        )
        .reset_index()
    )

    seller_tenure = (
        df.groupby("seller_id")
        .agg(
            first_order=("order_purchase_timestamp", "min"),
            last_order=("order_purchase_timestamp", "max")
        )
        .reset_index()
    )

    seller_tenure["seller_tenure_days"] = (
        seller_tenure["last_order"] -
        seller_tenure["first_order"]
    ).dt.days

    seller_features = seller_features.merge(
        seller_tenure[
            ["seller_id", "seller_tenure_days"]
        ],
        on="seller_id",
        how="left"
    )

    seller_features["avg_review"] = seller_features["avg_review"].fillna(
        seller_features["avg_review"].median()
    )

    seller_features["avg_delivery_days"] = seller_features["avg_delivery_days"].fillna(
        seller_features["avg_delivery_days"].median()
    )

    seller_features["seller_tenure_days"] = seller_features["seller_tenure_days"].fillna(0)

    seller_features["unique_categories"] = seller_features["unique_categories"].fillna(0)

    seller_features = seller_features[
        seller_features["total_orders"] >= 10
    ].copy()

    seller_features["high_risk"] = (
        seller_features["delay_rate"] > 0.15
    ).astype(int)

    output_path = PROCESSED_DIR / "seller_features.csv"

    seller_features.to_csv(
        output_path,
        index=False
    )


    print("=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)
    print(f"Rows              : {seller_features.shape[0]:,}")
    print(f"Columns           : {seller_features.shape[1]}")
    print(f"High Risk Sellers : {seller_features['high_risk'].sum():,}")
    print(f"Low Risk Sellers  : {(seller_features['high_risk']==0).sum():,}")
    print(f"Saved File        : {output_path}")
    print("=" * 60)

    return seller_features


if __name__ == "__main__":
    create_seller_features()