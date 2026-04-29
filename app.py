import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Customer Segmentation", layout="wide")


# -----------------------------
# Load Dataset and Models
# -----------------------------
rfm = pd.read_csv("rfm_data.csv")

with open("kmeans_model.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# -----------------------------
# Cluster Labels
# -----------------------------
# These cluster IDs match the labels already saved in rfm_data.csv:
# 0 = Inactive, 1 = High Value, 2 = Low Spender, 3 = Regular.
# KMeans cluster numbers are arbitrary, so do not re-rank them in the app.
cluster_labels = {
    0: (
        "Inactive Customer",
        "This customer has not purchased recently.",
        "Re-engage using emails and special deals.",
    ),
    1: (
        "High Value Customer",
        "This customer belongs to the highest-spending group.",
        "Offer loyalty rewards and premium services.",
    ),
    2: (
        "Low Spender",
        "This customer has low spending and low purchase frequency.",
        "Engage customer with offers and ads.",
    ),
    3: (
        "Regular Customer",
        "This customer purchases more often than most customers.",
        "Encourage more purchases using discounts.",
    ),
}


# -----------------------------
# Title Section
# -----------------------------
st.title("Customer Segmentation Dashboard")
st.markdown(
    "Analyze customer behavior using **RFM (Recency, Frequency, Monetary)** "
    "and predict their segment."
)


# -----------------------------
# Input Section
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    recency = st.number_input("Recency (days since last purchase)", min_value=0)

with col2:
    frequency = st.number_input("Frequency (number of purchases)", min_value=0)

with col3:
    monetary = st.number_input("Monetary Value (total spend)", min_value=0.0)


# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Customer Segment"):
    new_data = pd.DataFrame(
        {
            "Recency": [recency],
            "Frequency": [frequency],
            "Monetary": [monetary],
        }
    )

    new_scaled = scaler.transform(new_data)
    prediction = int(kmeans.predict(new_scaled)[0])
    result, insight, action = cluster_labels[prediction]

    st.subheader("Prediction Result")
    st.success(result)

    st.subheader("Customer Insights")
    st.info(insight)

    st.subheader("Recommended Action")
    st.write(action)

    st.subheader("Input Summary")
    st.write(f"- Recency: {recency} days")
    st.write(f"- Frequency: {frequency} purchases")
    st.write(f"- Monetary: Rs. {monetary}")

    if recency < 50:
        st.write("Customer is **recently active**")
    else:
        st.write("Customer is **not active recently**")

    if monetary > 5000:
        st.write("Customer is a **high spender**")
    else:
        st.write("Customer is a **low/moderate spender**")

    if frequency > 10:
        st.write("Customer shops **frequently**")
    else:
        st.write("Customer shops **occasionally**")


# -----------------------------
# Visual Graph
# -----------------------------
st.subheader("Customer Position in Dataset")

fig, ax = plt.subplots()
ax.scatter(rfm["Recency"], rfm["Monetary"], c=rfm["Cluster"], alpha=0.3)
ax.scatter(recency, monetary, c="red", s=200, label="Your Input")
ax.set_xlabel("Recency")
ax.set_ylabel("Monetary")
ax.legend()
st.pyplot(fig)


# -----------------------------
# KPI Metrics
# -----------------------------
st.subheader("Key Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("Recency", recency)
col2.metric("Frequency", frequency)
col3.metric("Monetary", f"Rs. {monetary}")


# -----------------------------
# Input Validation
# -----------------------------
if frequency > 10:
    st.warning("Frequency seems unusually high compared to dataset")

if monetary > 50000:
    st.warning("Monetary value is very high")


# -----------------------------
# Dataset Summary
# -----------------------------
st.subheader("Dataset Overview")
st.write(f"Total Customers: {len(rfm)}")
st.write("Clusters Created: 4")


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("About")
st.sidebar.info(
    """
This dashboard uses RFM analysis and K-Means clustering
to segment customers and provide insights.
"""
)

st.write("Cluster Centers:", kmeans.cluster_centers_)
