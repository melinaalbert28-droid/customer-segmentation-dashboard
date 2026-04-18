
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle

# Load RFM dataset
rfm = pd.read_csv("rfm_data.csv")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Customer Segmentation", layout="wide")

# -----------------------------
# Load Models
# -----------------------------
with open("kmeans_model.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -----------------------------
# Title Section
# -----------------------------
st.title("📊 Customer Segmentation Dashboard")
st.markdown("Analyze customer behavior using **RFM (Recency, Frequency, Monetary)** and predict their segment.")

# -----------------------------
# Input Section (Columns)
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    recency = st.number_input("📅 Recency (days since last purchase)", min_value=0)

with col2:
    frequency = st.number_input("🔁 Frequency (number of purchases)", min_value=0)

with col3:
    monetary = st.number_input("💰 Monetary Value (total spend)", min_value=0.0)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Customer Segment"):

    new_data = pd.DataFrame([[recency, frequency, monetary]],
                            columns=['Recency', 'Frequency', 'Monetary'])

    new_scaled = scaler.transform(new_data)
    prediction = kmeans.predict(new_scaled)[0]

    if prediction == 1:
        result = "High Value Customer 💰"
    elif prediction == 3:
        result = "Regular Customer 🛍️"
    elif prediction == 2:
        result = "Low Spender ⚠️"
    else:
        result = "Inactive Customer ❌"

    st.success(f"Predicted Segment: {result}")

    # -----------------------------
    # Segment Mapping + Insights + Recommendation
    # -----------------------------
    st.subheader("📌 Prediction Result")

    if prediction == 0:
        result = "💰 High Value Customer"
        insight = """
        ✔ Spends a lot and purchases frequently  
        ✔ Very important for business revenue  
        """
        action = "Offer loyalty rewards and premium services"

    elif prediction == 1:
        result = "🛍️ Regular Customer"
        insight = """
        ✔ Moderate spending and engagement  
        ✔ Consistent but not top-tier  
        """
        action = "Encourage more purchases using discounts"

    elif prediction == 2:
        result = "⚠️ Low Spender"
        insight = """
        ✔ Shops occasionally with low spending  
        ✔ Needs engagement  
        """
        action = "Engage customer with offers and ads"

    else:
        result = "❌ Inactive Customer"
        insight = """
        ✔ Has not purchased in a long time  
        ✔ Risk of churn  
        """
        action = "Re-engage using emails and special deals"


    # Display
    st.success(result)

    st.subheader("📈 Customer Insights")
    st.info(insight)

    st.subheader("💡 Recommended Action")
    st.success(action)

    # -----------------------------
    # Output Section
    # -----------------------------
    st.subheader("📌 Prediction Result")
    st.success(result)

    st.subheader("📈 Customer Insights")
    st.info(insight)
    # -----------------------------
    # Recommended Action
    # -----------------------------
    st.write("Prediction value:", prediction)
    st.subheader("💡 Recommended Action")
    if prediction == 1:
        st.success("Offer loyalty rewards and premium services")

    elif prediction == 3:
        st.info("Encourage more purchases using discounts")

    elif prediction == 2:
        st.warning("Engage customer with offers and ads")

    else:
        st.error("Re-engage using emails and special deals")


    # -----------------------------
    # Additional Analysis
    # -----------------------------
    st.subheader("📊 Input Summary")

    st.write(f"• Recency: {recency} days")
    st.write(f"• Frequency: {frequency} purchases")
    st.write(f"• Monetary: ₹{monetary}")

    # Simple interpretation
    if recency < 50:
        st.write("✅ Customer is **recently active**")
    else:
        st.write("⚠️ Customer is **not active recently**")

    if monetary > 5000:
        st.write("💰 Customer is a **high spender**")
    else:
        st.write("💸 Customer is a **low/moderate spender**")

    if frequency > 10:
        st.write("🔁 Customer shops **frequently**")
    else:
        st.write("📉 Customer shops **occasionally**")

# visual graph
import matplotlib.pyplot as plt

st.subheader("📊 Customer Position in Dataset")

fig, ax = plt.subplots()

ax.scatter(rfm['Recency'], rfm['Monetary'], c=rfm['Cluster'], alpha=0.3)

# Highlight user
ax.scatter(recency, monetary, c='red', s=200, label='Your Input')

ax.set_xlabel("Recency")
ax.set_ylabel("Monetary")
ax.legend()

st.pyplot(fig)

# KPI metrices
st.subheader("📌 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Recency", recency)
col2.metric("Frequency", frequency)
col3.metric("Monetary", f"₹{monetary}")

# input validation
if frequency > 10:
    st.warning("⚠️ Frequency seems unusually high compared to dataset")

if monetary > 50000:
    st.warning("⚠️ Monetary value is very high")

# dataset summary
st.subheader("📊 Dataset Overview")

st.write(f"Total Customers: {len(rfm)}")
st.write("Clusters Created: 4")

# sidebar
st.sidebar.title("About")
st.sidebar.info("""
This dashboard uses RFM analysis and K-Means clustering
to segment customers and provide insights.
""")