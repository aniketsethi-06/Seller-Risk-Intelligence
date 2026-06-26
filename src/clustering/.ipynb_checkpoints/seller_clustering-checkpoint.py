import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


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


def seller_clustering():

    print("=" * 60)
    print("Seller Clustering...")
    print("=" * 60)

    seller_features = pd.read_csv(
        PROCESSED_DIR / "seller_features.csv"
    )

    model = joblib.load(
        MODEL_DIR / "seller_risk_model.pkl"
    )


   cluster_features = [
    "delay_rate",
    "avg_review",
    "avg_delivery_days",
    "avg_price",
    "avg_freight",
    "total_orders",
    "unique_categories",
    "seller_tenure_days"
    ]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
        seller_features[cluster_features]
    )

kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

seller_features["cluster"] = kmeans.fit_predict(
        X_scaled
    )

pca = PCA(
        n_components=2,
        random_state=42
    )

X_pca = pca.fit_transform(X_scaled)

seller_features["PC1"] = X_pca[:,0]
    seller_features["PC2"] = X_pca[:,1]

    cluster_summary = (
        seller_features
        .groupby("cluster")
        .agg(
             Sellers=("seller_id","count"),
            Avg_Risk=("risk_score","mean"),
            Avg_Review=("avg_review","mean"),
            Avg_Delivery=("avg_delivery_days","mean"),
            Avg_Freight=("avg_freight","mean"),
            Avg_Orders=("total_orders","mean")
        )
        .round(2)
    )

    print(cluster_summary)

    cluster_names = {}

    highest_risk = cluster_summary["Avg_Risk"].idxmax()
    highest_orders = cluster_summary["Avg_Orders"].idxmax()
    highest_freight = cluster_summary["Avg_Freight"].idxmax()

    for cluster in cluster_summary.index:

        if cluster == highest_risk:
            cluster_names[cluster] = "High-Risk Sellers"

        elif cluster == highest_orders:
            cluster_names[cluster] = "Enterprise Sellers"

        elif cluster == highest_freight:
            cluster_names[cluster] = "Freight-Heavy Sellers"

        else:
            cluster_names[cluster] = "Reliable Sellers"

    seller_features["cluster_name"] = (
        seller_features["cluster"]
        .map(cluster_names)
    )

    seller_features["risk_probability"] = model.predict_proba(
        seller_features[FEATURES]
    )[:,1]
    
    seller_features["risk_score"] = (
        seller_features["risk_probability"] * 100
    ).round(2)

    plt.figure(figsize=(10,7))

    sns.scatterplot(
        data=seller_features,
        x="PC1",
        y="PC2",
        hue="cluster_name",
        palette="Set2",
        s=60
    )

    plt.title("Seller Segmentation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cluster_plot.png",
        dpi=300
    )

    plt.close()

    seller_features.to_csv(
        PROCESSED_DIR / "seller_clusters.csv",
        index=False
    )

    print("\nSeller clustering completed.")

    return seller_features


if __name__ == "__main__":

    seller_clustering()