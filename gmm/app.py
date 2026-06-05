import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# Load Dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Select Features
X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# GMM Model
gmm = GaussianMixture(
    n_components=5,
    random_state=42
)

clusters = gmm.fit_predict(X_scaled)

# Add Cluster Column
df["Cluster"] = clusters

# Streamlit Page
st.set_page_config(
    page_title="Gaussian Mixture Model",
    page_icon="📊"
)

st.title("📊 Customer Segmentation using GMM")

st.write(
    "Gaussian Mixture Model (GMM) for Customer Segmentation"
)

# Dataset
if st.checkbox("Show Dataset"):
    st.dataframe(df.head())

# Cluster Count
st.subheader("Cluster Distribution")
st.write(df["Cluster"].value_counts())

# Visualization
if st.checkbox("Show Cluster Plot"):

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        c=df["Cluster"]
    )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.set_title("GMM Clusters")

    st.pyplot(fig)

# User Input
st.subheader("Predict Customer Cluster")

income = st.number_input(
    "Annual Income (k$)",
    min_value=1,
    max_value=200,
    value=50
)

score = st.number_input(
    "Spending Score (1-100)",
    min_value=1,
    max_value=100,
    value=50
)

if st.button("Predict Cluster"):

    sample = np.array(
        [[income, score]]
    )

    sample_scaled = scaler.transform(sample)

    cluster = gmm.predict(
        sample_scaled
    )[0]

    probability = gmm.predict_proba(
        sample_scaled
    )[0]

    st.success(
        f"Predicted Cluster: {cluster}"
    )

    st.write(
        "Cluster Probabilities:"
    )

    st.write(probability)