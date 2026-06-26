import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Seller Risk Intelligence",
    page_icon="📦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

seller_data = pd.read_csv(
    DATA_DIR / "seller_clusters.csv"
)

model = joblib.load(
    MODEL_DIR / "seller_risk_model.pkl"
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




st.sidebar.title("📦 Seller Risk Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Seller Risk Predictor",
        "Seller Analytics",
        "Business Insights"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("📈 Project Stats")

st.sidebar.metric(
    "Total Sellers",
    seller_data.shape[0]
)

st.sidebar.metric(
    "High Risk",
    int(seller_data["high_risk"].sum())
)

st.sidebar.metric(
    "Clusters",
    seller_data["cluster"].nunique()
)



st.sidebar.divider()

st.sidebar.subheader("🤖 Model Performance")

st.sidebar.metric(
    "Accuracy",
    "84.5%"
)

st.sidebar.metric(
    "ROC-AUC",
    "0.811"
)

st.sidebar.metric(
    "Precision",
    "0.44"
)

st.sidebar.metric(
    "Recall",
    "0.53"
)




st.sidebar.divider()


st.sidebar.subheader("🤖 ML Model")

st.sidebar.write("Model : XGBoost")

st.sidebar.write("Clustering : K-Means")

st.sidebar.write("Features : 7")

st.sidebar.write("Dataset : Olist")


csv = seller_data.to_csv(index=False)

st.sidebar.download_button(
    "⬇ Download Data",
    csv,
    "seller_report.csv",
    "text/csv"
)








if page == "Dashboard":

    st.title("📊 Seller Risk Intelligence Dashboard")
 
    col1,col2,col3,col4,col5 = st.columns(5)
    
    with col1:
        st.metric(
            "Total Sellers",
            seller_data.shape[0]
        )
    
    with col2:
        st.metric(
            "High Risk Sellers",
            seller_data["high_risk"].sum()
        )
    
    with col3:
        st.metric(
            "Delay Rate",
            f"{seller_data['delay_rate'].mean()*100:.2f}%"
        )
    
    with col4:
        st.metric(
            "Avg Review",
            round(
                seller_data["avg_review"].mean(),
                2
            )
        )
    
    with col5:
        st.metric(
            "Avg Delivery",
            round(
                seller_data["avg_delivery_days"].mean(),
                2
            )
        )
    
    
    
    
    cluster_counts = (
        seller_data["cluster_name"]
        .value_counts()
        .reset_index()
    )
    
    cluster_counts.columns = [
        "Cluster",
        "Count"
    ]
    
    fig = px.pie(
        cluster_counts,
        names="Cluster",
        values="Count",
        title="Seller Cluster Distribution",
        color="Cluster",
        color_discrete_map={
            "Reliable Sellers": "#2ecc71",
            "High-Risk Sellers": "#e74c3c",
            "Enterprise Sellers": "#3498db",
            "Freight-Heavy Sellers": "#f39c12"
        }
    )
    
    st.plotly_chart(
        fig,
        use_container_width=True
    )
    
    
    
    
    
    st.subheader(
        "Top High Risk Sellers"
    )
    
    top = (
        seller_data
        .sort_values(
            "risk_score",
            ascending=False
        )
        [
            [
                "seller_id",
                "risk_score",
                "avg_review",
                "cluster_name"
            ]
        ]
        .head(10)
    )
    
    st.dataframe(
        top,
        use_container_width=True
    )
    
    
    
    
    
    fig = px.histogram(
        seller_data,
        x="risk_score",
        nbins=25,
        title="Seller Risk Distribution"
    )
    
    st.plotly_chart(
        fig,
        use_container_width=True
    )




  

if page == "Seller Risk Predictor":

    st.title("🤖 Seller Risk Predictor")

    st.write("Enter seller information to estimate delivery risk.")

    col1, col2 = st.columns(2)

    with col1:

        total_orders = st.number_input(
            "Total Orders",
            min_value=1,
            value=50
        )

        avg_review = st.slider(
            "Average Review Score",
            1.0,
            5.0,
            4.0
        )

        avg_delivery = st.number_input(
            "Average Delivery Days",
            min_value=1.0,
            value=12.0
        )

        avg_price = st.number_input(
            "Average Product Price",
            min_value=1.0,
            value=120.0
        )

    with col2:

        avg_freight = st.number_input(
            "Average Freight Cost",
            min_value=1.0,
            value=20.0
        )

        unique_categories = st.number_input(
            "Unique Categories",
            min_value=1,
            value=2
        )

        seller_tenure = st.number_input(
            "Seller Tenure (Days)",
            min_value=1,
            value=300
        )

    if st.button("Predict Seller Risk"):

        input_df = pd.DataFrame({

            "total_orders":[total_orders],

            "avg_review":[avg_review],

            "avg_delivery_days":[avg_delivery],

            "avg_price":[avg_price],

            "avg_freight":[avg_freight],

            "unique_categories":[unique_categories],

            "seller_tenure_days":[seller_tenure]

        })

        probability = model.predict_proba(input_df)[0][1]

        prediction = model.predict(input_df)[0]

        st.metric(
            "Risk Probability",
            f"{probability*100:.2f}%"
        )

        if prediction == 1:

            st.error("⚠ High Risk Seller")

        else:

            st.success("✅ Reliable Seller")







elif page == "Seller Analytics":

    st.title("📈 Seller Analytics")

    st.subheader("Cluster-wise Seller Distribution")

    cluster_summary = (
        seller_data
        .groupby("cluster_name")
        .agg(
            Sellers=("seller_id","count"),
            Avg_Risk=("risk_score","mean"),
            Avg_Review=("avg_review","mean"),
            Avg_Delivery=("avg_delivery_days","mean"),
            Avg_Freight=("avg_freight","mean"),
            Avg_Orders=("total_orders","mean")
        )
        .round(2)
        .reset_index()
    )

    st.dataframe(
        cluster_summary,
        use_container_width=True
    )


    st.subheader("Top 20 Highest Risk Sellers")

    top_risk = (
        seller_data
        .sort_values(
            "risk_score",
            ascending=False
        )
        [
            [
                "seller_id",
                "risk_score",
                "delay_rate",
                "avg_review",
                "avg_delivery_days",
                "cluster_name"
            ]
        ]
        .head(20)
    )

    st.dataframe(
        top_risk,
        use_container_width=True
    )


    col1, col2 = st.columns(2)

    with col1:

        fig = px.box(
            seller_data,
            x="cluster_name",
            y="avg_review",
            color="cluster_name",
            title="Review Score by Cluster"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.box(
            seller_data,
            x="cluster_name",
            y="avg_delivery_days",
            color="cluster_name",
            title="Delivery Days by Cluster"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            seller_data,
            x="risk_score",
            nbins=30,
            color="high_risk",
            title="Risk Score Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.histogram(
            seller_data,
            x="delay_rate",
            nbins=30,
            title="Delay Rate Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    st.subheader("Search Seller")

    seller = st.selectbox(
        "Select Seller ID",
        seller_data["seller_id"].sort_values()
    )

    seller_info = seller_data[
        seller_data["seller_id"] == seller
    ]

    st.dataframe(
        seller_info,
        use_container_width=True
    )






elif page == "Business Insights":

    st.title("💼 Business Insights")

    total_sellers = seller_data.shape[0]

    high_risk = seller_data["high_risk"].sum()

    reliable = (
        seller_data["cluster_name"]
        == "Reliable Sellers"
    ).sum()

    enterprise = (
        seller_data["cluster_name"]
        == "Enterprise Sellers"
    ).sum()

    freight = (
        seller_data["cluster_name"]
        == "Freight-Heavy Sellers"
    ).sum()

    col1,col2,col3,col4 = st.columns(4)

    with col1:

        st.metric(
            "High Risk %",
            f"{high_risk/total_sellers*100:.1f}%"
        )

    with col2:

        st.metric(
            "Reliable Sellers",
            reliable
        )

    with col3:

        st.metric(
            "Enterprise Sellers",
            enterprise
        )

    with col4:

        st.metric(
            "Freight Heavy",
            freight
        )


    st.divider()


    st.subheader("Cluster Comparison")

    cluster_summary = (
        seller_data
        .groupby("cluster_name")
        .agg(
            Avg_Risk=("risk_score","mean"),
            Avg_Review=("avg_review","mean"),
            Avg_Delivery=("avg_delivery_days","mean"),
            Avg_Freight=("avg_freight","mean")
        )
        .reset_index()
    )


    fig = px.bar(
        cluster_summary,
        x="cluster_name",
        y="Avg_Risk",
        color="cluster_name",
        title="Average Risk Score by Cluster"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    fig = px.bar(
        cluster_summary,
        x="cluster_name",
        y="Avg_Review",
        color="cluster_name",
        title="Average Review Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    fig = px.bar(
        cluster_summary,
        x="cluster_name",
        y="Avg_Delivery",
        color="cluster_name",
        title="Average Delivery Days"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    from PIL import Image
  
    st.image(
        OUTPUT_DIR / "shap_summary.png",
        caption="SHAP Feature Importance",
        use_container_width=True
    )


    st.divider()

    st.subheader("Business Recommendations")

    st.success(
    """
    ✅ Prioritize Reliable Sellers for premium partnerships.
    
    ✅ Continuously monitor High-Risk Sellers to reduce delivery failures.
    
    ✅ Enterprise Sellers contribute significant order volume and should receive dedicated account management.
    
    ✅ Freight-Heavy Sellers should be reviewed for logistics optimization to reduce shipping costs.
    
    ✅ Monitor sellers with declining review scores as an early warning indicator.
    """
    )