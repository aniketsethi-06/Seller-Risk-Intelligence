import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"


def load_data():

    orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
    items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
    customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
    sellers = pd.read_csv(DATA_DIR / "olist_sellers_dataset.csv")
    products = pd.read_csv(DATA_DIR / "olist_products_dataset.csv")
    reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")
    payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")

    return (
        orders,
        items,
        customers,
        sellers,
        products,
        reviews,
        payments,
    )

def merge_data():

    (
        orders,
        items,
        customers,
        sellers,
        products,
        reviews,
        payments,
    ) = load_data()

    print("=" * 60)
    print("Merging Olist datasets...")
    print("=" * 60)

    df = orders.merge(
        items,
        on="order_id",
        how="left"
    )

    df = df.merge(
        customers,
        on="customer_id",
        how="left"
    )

    df = df.merge(
        sellers,
        on="seller_id",
        how="left"
    )

    df = df.merge(
        products,
        on="product_id",
        how="left"
    )

    df = df.merge(
        reviews[
            [
                "order_id",
                "review_score"
            ]
        ],
        on="order_id",
        how="left"
    )


    payment_agg = (
        payments.groupby("order_id")
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max")
        )
        .reset_index()
    )

    df = df.merge(
        payment_agg,
        on="order_id",
        how="left"
    )

    date_cols = [

        "order_purchase_timestamp",

        "order_approved_at",

        "order_delivered_carrier_date",

        "order_delivered_customer_date",

        "order_estimated_delivery_date"

    ]

    for col in date_cols:

        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )


    df = df[
        df["order_delivered_customer_date"].notna()
    ].copy()



    df["is_late"] = (
        df["order_delivered_customer_date"]
        >
        df["order_estimated_delivery_date"]
    ).astype(int)

    df["delivery_days"] = (
        df["order_delivered_customer_date"]
        -
        df["order_purchase_timestamp"]
    ).dt.days

    df["order_month"] = (
        df["order_purchase_timestamp"]
        .dt.month
    )


    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = PROCESSED_DIR / "merged_data.csv"

    df.to_csv(
        output_path,
        index=False
    )



    print("=" * 60)
    print("MERGE COMPLETED")
    print("=" * 60)
    print(f"Rows              : {df.shape[0]:,}")
    print(f"Columns           : {df.shape[1]}")
    print(f"Delay Rate        : {df['is_late'].mean():.2%}")
    print(f"Saved File        : {output_path}")
    print("=" * 60)

    return df


if __name__ == "__main__":

    merge_data()