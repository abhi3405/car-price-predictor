import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set Page Config
st.set_page_config(
    page_title="Car Price Predictor Pro",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI styling and effects
st.markdown("""
<style>
    /* Main Background & Fonts */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Modern Header Styling */
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }

    /* Glassmorphism Input Cards */
    div[data-testid="stForm"] {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }

    /* Button Styling with Hover Effects */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #2563eb, #3b82f6) !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 0.75rem 1.5rem !important;
        transition: all 0.3s ease-in-out !important;
        box-shadow: 0 4px 14px 0 rgba(37, 99, 235, 0.39) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px 0 rgba(37, 99, 235, 0.55) !important;
        background: linear-gradient(90deg, #1d4ed8, #2563eb) !important;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
    }
    .metric-title {
        color: #64748b;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }

    /* Result Highlight Box */
    .result-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.25) 100%);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(16, 185, 129, 0.2);
    }
    .result-label {
        color: #a7f3d0;
        font-size: 1.1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .result-value {
        color: #34d399;
        font-size: 3rem;
        font-weight: 800;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Load trained model pipeline
@st.cache_resource
def load_model():
    return joblib.load("car_price_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'car_price_model.pkl' not found. Please run 'train_model.py' first.")
    st.stop()

# Sidebar Setup
with st.sidebar:
    st.title("💡 Analytics Overview")
    st.markdown("This machine learning system uses a tuned **Random Forest Regressor** to predict car resale value.")
    st.divider()
    st.markdown("### Model Metrics")
    st.metric(label="R² Accuracy Score", value="96.23%")
    st.metric(label="Mean Absolute Error", value="₹ 0.61 Lakhs")
    st.divider()
    st.info("💡 **Pro Tip:** Showroom price and vehicle age are the top two features influencing valuation.")

# Header Section
st.markdown('<div class="main-title">🚗 Car Selling Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Enter key vehicle details below to obtain an instant, ML-driven valuation estimate.</div>', unsafe_allow_html=True)

# Input Form
with st.form("valuation_form"):
    st.markdown("### 📋 Vehicle Details")
    
    col1, col2 = st.columns(2)

    with col1:
        present_price = st.number_input(
            "Showroom / Original Price (in Lakhs)", 
            min_value=0.1, max_value=100.0, value=7.5, step=0.1,
            help="Original showroom price of the car when bought new."
        )
        kms_driven = st.number_input(
            "Kilometers Driven", 
            min_value=0, max_value=500000, value=30000, step=1000
        )
        years_of_service = st.number_input(
            "Age of Car (Years)", 
            min_value=0, max_value=30, value=5, step=1
        )
        owner = st.selectbox(
            "Previous Owners", 
            options=[0, 1, 2, 3],
            format_func=lambda x: "First Owner" if x==0 else f"{x} Previous Owner(s)"
        )

    with col2:
        fuel_type = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "CNG"])
        seller_type = st.selectbox("Seller Type", options=["Dealer", "Individual"])
        transmission = st.selectbox("Transmission Type", options=["Manual", "Automatic"])

    st.markdown("<br>", unsafe_allow_html=True)
    submit_button = st.form_submit_button(label="⚡ Calculate Estimated Price")

# Prediction Output
if submit_button:
    input_data = pd.DataFrame([{
        'present_price': present_price,
        'kms_driven': kms_driven,
        'owner': owner,
        'fuel_type': fuel_type,
        'seller_type': seller_type,
        'transmission': transmission,
        'car_age': years_of_service
    }])

    # Predict
    predicted_price = model.predict(input_data)[0]
    final_price = max(0.0, float(predicted_price))

    # Display Result Highlight Box
    st.markdown(f"""
    <div class="result-box">
        <div class="result-label">Estimated Resale Value</div>
        <div class="result-value">₹ {final_price:.2f} Lakhs</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Feature Summary Quick Cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-title">Vehicle Age</div>
            <div class="metric-value">{years_of_service} Years</div>
        </div>
        ''', unsafe_allow_html=True)
    with m2:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-title">Distance Driven</div>
            <div class="metric-value">{kms_driven:,} km</div>
        </div>
        ''', unsafe_allow_html=True)
    with m3:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-title">Transmission</div>
            <div class="metric-value">{transmission}</div>
        </div>
        ''', unsafe_allow_html=True)