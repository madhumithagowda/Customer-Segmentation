import streamlit as st
import numpy as np
import pickle

with open('kmeans.pkl', 'rb') as f:
    kmeans = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

st.set_page_config(page_title="Customer Segmentation", page_icon="🎯", layout="centered")

st.title("🎯 Customer Segmentation")
st.markdown("Enter customer details to identify which segment they belong to.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    annual_income = st.number_input("Annual Income ($)", 10000, 200000, 60000, 1000)
    purchase_amount = st.number_input("Purchase Amount ($)", 100, 10000, 1500, 100)

with col2:
    purchase_frequency = st.number_input("Purchase Frequency (times/year)", 1, 50, 10)
    loyalty_score = st.slider("Loyalty Score", 1, 10, 5)

st.markdown("---")

# Segment descriptions
segment_info = {
    0: {
        "name": "💎 Premium Customers",
        "color": "success",
        "description": "High income, high spending customers. Most valuable segment.",
        "recommendation": "Offer exclusive loyalty rewards, premium products, and VIP services."
    },
    1: {
        "name": "🛒 Budget Loyal Customers",
        "color": "info",
        "description": "Lower income but purchase frequently and are loyal.",
        "recommendation": "Offer value deals, discounts, and bundle offers to keep them engaged."
    },
    2: {
        "name": "💤 Potential Customers",
        "color": "warning",
        "description": "High income but low purchase frequency — not fully engaged yet.",
        "recommendation": "Send targeted re-engagement campaigns and personalized offers."
    },
    3: {
        "name": "⚠️ At-Risk Customers",
        "color": "error",
        "description": "Low income, low frequency, low loyalty — likely to churn.",
        "recommendation": "Offer special introductory deals and improve customer experience."
    }
}

if st.button("🔍 Find Customer Segment", use_container_width=True):
    input_data = np.array([[annual_income, purchase_amount, purchase_frequency, loyalty_score]])
    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]

    info = segment_info[cluster]

    st.markdown("---")
    st.markdown(f"### {info['name']}")

    if info['color'] == 'success':
        st.success(info['description'])
    elif info['color'] == 'info':
        st.info(info['description'])
    elif info['color'] == 'warning':
        st.warning(info['description'])
    else:
        st.error(info['description'])

    st.markdown(f"**💡 Business Recommendation:** {info['recommendation']}")

    st.markdown("---")
    st.markdown("**Customer Summary:**")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Annual Income", f"${annual_income:,}")
    col2.metric("Purchase Amount", f"${purchase_amount:,}")
    col3.metric("Frequency", f"{purchase_frequency}/yr")
    col4.metric("Loyalty Score", f"{loyalty_score}/10")

    st.markdown("---")
    st.markdown("**All Customer Segments:**")
    for k, v in segment_info.items():
        marker = "👈 **This customer**" if k == cluster else ""
        st.markdown(f"- **Cluster {k}:** {v['name']} {marker}")

st.markdown("---")
st.caption("Built with Streamlit | Customer Segmentation K-Means")