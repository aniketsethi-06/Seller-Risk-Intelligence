# 📦 Seller Risk Intelligence

An end-to-end Machine Learning project that predicts seller risk and segments sellers into meaningful business categories using the Olist Brazilian E-commerce dataset. The project includes a complete data pipeline, risk prediction model, seller clustering, and an interactive Streamlit dashboard for business insights.

---

## 🚀 Features

- End-to-End Data Processing Pipeline
- Seller Feature Engineering
- Seller Risk Prediction using XGBoost
- Seller Segmentation using K-Means Clustering
- Interactive Streamlit Dashboard
- Business Insights and Analytics

---

## 📂 Project Structure

```
Seller Risk Intelligence/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│       ├── merged_data.csv
│       ├── seller_features.csv
│       └── seller_clusters.csv
│
├── models/
│   └── seller_risk_model.pkl
│
├── outputs/
│   └── cluster_plot.png
│
├── src/
│   ├── data/
│   │   └── merge_data.py
│   ├── features/
│   │   └── feature_engineering.py
│   ├── models/
│   │   └── train_model.py
│   └── clustering/
│       └── seller_clustering.py
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

**Dataset:** Olist Brazilian E-Commerce Public Dataset

The dataset contains information about:

- Orders
- Sellers
- Customers
- Products
- Reviews
- Payments
- Delivery Information

---

## ⚙️ Machine Learning Pipeline

1. Merge raw datasets
2. Engineer seller-level features
3. Train an XGBoost classifier to predict seller risk
4. Calculate seller risk scores
5. Segment sellers using K-Means clustering
6. Visualize insights through a Streamlit dashboard

---

## 🤖 Models Used

### Seller Risk Prediction

- XGBoost Classifier

### Seller Segmentation

- K-Means Clustering

---

## 📈 Dashboard

The Streamlit dashboard includes:

- Overall Seller Statistics
- Seller Risk Prediction
- Seller Analytics
- Cluster Distribution
- Business Insights
- Interactive Visualizations

---

## 🏷 Seller Segments

- ✅ Reliable Sellers
- ⚠️ High-Risk Sellers
- 🏢 Enterprise Sellers
- 🚚 Freight-Heavy Sellers

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly
- Matplotlib
- Seaborn
- Streamlit

---

## ▶️ Installation

Clone the repository

```bash
git clone <repository-link>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## 📌 Future Improvements

- Hyperparameter Optimization
- Explainable AI using SHAP
- Real-Time Risk Monitoring
- Automated Model Retraining

---

## 👨‍💻 Author

**Aniket Sethi**