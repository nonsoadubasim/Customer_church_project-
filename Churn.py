# Step 1 
# Import my Libraries from Python

import streamlit as st
import pandas as pd 
import numpy as np 
import joblib 
import matplotlib.pyplot as plt
import importlib
import importlib.util
import sys
import sklearn
import scipy
from datetime import datetime

from io import BytesIO

REPORTLAB_AVAILABLE = importlib.util.find_spec("reportlab") is not None

print("Imported successfully")

# Step 2:
# Set up my Streamlit page 

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []


# ==========================================
# CHURN AI - PROFESSIONAL WEBSITE DESIGN
# ==========================================

# CUSTOM CSS

st.markdown("""
<style>

/* Main Background */
.stApp {
    background:
        radial-gradient(
            circle at 15% 20%,
            rgba(124, 58, 237, 0.10),
            transparent 35%
        ),
        radial-gradient(
            circle at 85% 75%,
            rgba(34, 211, 238, 0.15),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #080817,
            #11112b,
            #080817
        );
        background-size: 200% 200%;
        animation: ambientGlow 15s ease-in-out infinite;
        background-attachment: fixed;
        color: white;
}
        
@keyframes ambientGlow {
    0% {
        background-position: 0% 50%;
    }
    50% {
        background-position: 100% 50%;
    }
    100% {
        background-position: 0% 50%;
    }
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(192, 132, 252, 0.45) !important;
    border-radius: 16px !important;
    
    box-shadow:
        0 0 8px rgba(168, 85, 247, 0.15), 
        0 0 20px rgba(124, 58, 237, 0.10);
        
    transition: all 0.35s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #c084fc !important;
    
    box-shadow:
        0 0 12px rgba(192, 132, 252, 0.35),
        0 0 28px rgba(124, 58, 237, 0.25);
        
    transform: translateY(-3px);    
}

/* Main Content */
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Headings */
h1, h2, h3 {
    color: white !important;
}

/* Paragraphs */
p {
    color: #c5c5d8;
}

/* Input Fields */
.stSelectbox,
.stNumberInput,
.stSlider {
    background-color: transparent;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(
        90deg,
        #8b5cf6,
        #c084fc
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 25px;
    font-weight: bold;
}

/* Button Hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    box-shadow: 0 0 20px #a855f7;
    color: white;
}

/* Prediction Cards */
[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #191933,
        #252044
    );
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #7047b8;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #15132e, #251442);
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #7047b8;
}

[data-testid="stMetricLabel"] {
    color: #c084fc !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-weight: bold;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #9333ea);
    color: white !important;
    border: 1px solid #c084fc;
    border-radius: 10px;
    font-weight: bold;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #9333ea, #c084fc);
    border: 1px solid white;
    transform: translateY(-2px);
}

div[data-baseweb="select"] > div {
    background-color: #15132e !important;
    border-color: #7047b8 !important;
}

div[data-baseweb="input"] > div {
    background-color: #15132e !important;
    border-color: #7047b8 !important;
}

div[data-baseweb="input"] input {
    color: white !important;
}

div[data-baseweb="select"] * {
    color: white !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(135deg, #11112b, #1d1535);
    border: 1px solid #7047b8 !important;
    border-radius: 14px !important;
    padding: 10px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3 {
    margin-bottom: 15px;
}

.stMarkdown {
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
.stLinkButton > a {
    background: linear-gradient(90deg, #7c3aed, #9333ea) !important;
    color: white !important;
    border: 1px solid #c084fc !important;
    border-radius: 10px !important;
    font-weight: bold !important;
    transition: 0.3s ease;
}

.stLinkButton > a:hover {
    background: linear-gradient(90deg, #9333ea, #c084fc) !important;
    border: 1px solid white !important;
    transform: translateY(-3px);
}

h2 {
    color: #c084fc !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
}

h3 {
    color: #a78bfa !important;
    font-weight: 700 !important;
}

hr {
    border-color: #7047b8 !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# CHURN AI NAVIGATION SIDEBAR
# ==========================================

st.sidebar.title("✦ ChurnAI")

st.sidebar.caption(
    "Intelligent Customer Analytics"
)

st.sidebar.divider()

st.sidebar.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #080817,
        #15132e,
        #080817
    );
}

[data-testid="stSidebar"] h3 {
    color: #c084fc !important;
}

[data-testid="stSidebar"] p {
    color: #c5c5d8;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 🧭 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "📊 Analytics Overview",
        "🤖 Churn Prediction",
        "📜 Prediction History",
        "👨‍💻 About ChurnAI"
    ],
    label_visibility="collapsed"
)

# ==================================
# CHURN AI PREMIUM HEADER
# ==================================

if page == "🏠 Home":

    st.title("⭐ Welcome to ChurnAI")

    st.write(
        "Welcome to your Intelligent Customer Analytics Platform. "
        "Discover customer Insight and predict churn with AI."
    )
    st.caption(
        "Analyze customer insights, predict churn and make smarter business decisions with AI"
    )

    st.markdown("""
<div style="background-color:#11112b; padding:20px 30px; border-bottom:2px solid #7047b8; border-radius:10px;">

<h2 style="color:#c084fc; margin:0;">
✦ ChurnAI
</h2>

<p style="color:#b8b5d1; margin:5px 0 15px 0;">
Intelligent Customer Analytics Platform
</p>

<p style="color:white; margin:0; font-size:14px;">
Home &nbsp;&nbsp;&nbsp; Analytics &nbsp;&nbsp;&nbsp; Prediction &nbsp;&nbsp;&nbsp; About
</p>

</div>
    """, unsafe_allow_html=True)

    # ==================================
    # CHURN AI HERO SECTION
    # ==================================

    st.markdown("""
<div style="
    background-color:#15132e;
    padding:65px 25px;
    text-align:center;
    border-radius:15px;
    margin-top:25px;
    border:1px solid #35265c;
">

<p style="color:#c084fc; font-size:13px; letter-spacing:3px;">
INTELLIGENT CUSTOMER ANALYTICS
</p>

<h1 style="color:white; font-size:42px; margin-bottom:5px;">
Predict Customer Churn
</h1>

<h1 style="color:#c084fc; font-size:42px; margin-top:0;">
Before It Happens.
</h1>

<p style="color:#c5c5d8; font-size:17px;">
Leverage Machine Learning to identify customers at risk,
<br>
understand customer behaviour and make smarter business decisions.
</p>

</div>
    """, unsafe_allow_html=True)

    st.markdown("""
<h2 style="color:white; text-align:center; margin-top:40px;">
Explore ChurnAI
</h2>

<p style="color:#b8b5d1; text-align:center;">
Powerful insights to understand and prevent customer churn.
</p>
""", unsafe_allow_html=True)
    
elif page == "📊 Analytics Overview":

    st.write("## 📊 Analytics Overview")
    st.write("A snapshot of customer retention performance.")
    
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", "7,043")

    with col2:
        st.metric("Churned Customers", "1,869")

    with col3:
        st.metric("Retained Customers", "5,174")

    with col4:
        st.metric("Churn Rate", "26.54%")
        
elif page == "🤖 Churn Prediction":    
    st.title("📊 Customer Churn Prediction")
    st.write(
    "Predict Customer churn using our trained Machine Learning Model."
)  
    
elif page == "📜 Prediction History":
    st.title("📜 Prediction History")
    
elif page == "👨‍💻 About ChurnAI":
    st.title("👨‍💻 About ChurnAI")
    
    
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background:#15132e; padding:25px; border-radius:12px; border:1px solid #7047b8; min-height:180px;">
        <h2 style="color:#c084fc;">📊</h2>
        <h3 style="color:white;">Customer Insights</h3>
        <p style="color:#b8b5d1;">Understand customer behaviour and discover important business patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#15132e; padding:25px; border-radius:12px; border:1px solid #7047b8; min-height:180px;">
        <h2 style="color:#c084fc;">🤖</h2>
        <h3 style="color:white;">Churn Prediction</h3>
        <p style="color:#b8b5d1;">Use machine learning to identify customers who may leave your business.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background:#15132e; padding:25px; border-radius:12px; border:1px solid #7047b8; min-height:180px;">
        <h2 style="color:#c084fc;">💡</h2>
        <h3 style="color:white;">Smart Decisions</h3>
        <p style="color:#b8b5d1;">Turn customer data into actionable business insights.</p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# CHURN AI INFORMATION CENTER
# ==========================================

st.markdown("""
<div style="
    margin-top:50px;
    margin-bottom:25px;
    text-align:center;
">

<h1 style="color:#c084fc;">
📚 Information Center
</h1>

<p style="color:#b8b5d1; font-size:16px;">
Everything you need to know about ChurnAI,
its technology and its impact on customer retention.
</p>

</div>
""", unsafe_allow_html=True)


info_col1, info_col2 = st.columns(2)

with info_col1:

    st.markdown("""
    <div style="
        background:#15132e;
        padding:25px;
        border-radius:15px;
        border:1px solid #7047b8;
        min-height:230px;
    ">

    <h2 style="color:#c084fc;">🎯 About ChurnAI</h2>

    <p style="color:#d1d5db;">
    ChurnAI is an intelligent customer analytics
    platform designed to predict customer churn
    using Machine Learning.
    </p>

    <p style="color:#b8b5d1;">
    It helps businesses understand customer behaviour,
    identify potential customer losses and develop
    effective retention strategies.
    </p>

    </div>
    """, unsafe_allow_html=True)


with info_col2:

    st.markdown("""
    <div style="
        background:#15132e;
        padding:25px;
        border-radius:15px;
        border:1px solid #7047b8;
        min-height:230px;
    ">

    <h2 style="color:#c084fc;">⚙️ How It Works</h2>

    <p style="color:#d1d5db;">
    ChurnAI analyses customer information through
    a trained Random Forest Machine Learning model.
    </p>

    <p style="color:#b8b5d1;">
    It generates churn predictions, probability
    scores, customer risk assessments and
    retention recommendations.
    </p>

    </div>
    """, unsafe_allow_html=True)


info_col3, info_col4 = st.columns(2)

with info_col3:

    st.markdown("""
    <div style="
        background:#15132e;
        padding:25px;
        border-radius:15px;
        border:1px solid #7047b8;
        min-height:230px;
    ">

    <h2 style="color:#c084fc;">🧠 Technology Stack</h2>

    <p style="color:#d1d5db;">
    ChurnAI is developed using modern Python
    technologies and Machine Learning tools.
    </p>

    <p style="color:#b8b5d1;">
    Python • Pandas • NumPy • Scikit-learn
    • Random Forest • Streamlit • Matplotlib
    </p>

    </div>
    """, unsafe_allow_html=True)


with info_col4:

    st.markdown("""
    <div style="
        background:#15132e;
        padding:25px;
        border-radius:15px;
        border:1px solid #7047b8;
        min-height:230px;
    ">

    <h2 style="color:#c084fc;">💡 Business Benefits</h2>

    <p style="color:#d1d5db;">
    Understanding customer churn allows businesses
    to make better decisions.
    </p>

    <p style="color:#b8b5d1;">
    Identify at-risk customers, improve customer
    satisfaction, strengthen loyalty and support
    long-term business growth.
    </p>

    </div>
    """, unsafe_allow_html=True)


st.markdown("""
<div style="
    background:#11112b;
    padding:22px;
    margin-top:25px;
    border-radius:12px;
    border-left:4px solid #c084fc;
">

<h3 style="color:#c084fc;">🔍 Important Note</h3>

<p style="color:#b8b5d1;">
ChurnAI generates predictions based on patterns
learned from historical customer data. These
predictions are estimates and should support
business decision-making.
</p>

</div>
""", unsafe_allow_html=True)


# Step 3:
# Load my trained machine learning model

saved_data = joblib.load("customer_churn_model.pkl")
preprocessor = joblib.load("customer_churn_preprocessor.pkl")

# Extract the trained model Random Forest model

model = saved_data["model"]

# Extract the features names

features = saved_data["feature_names"]

# Extract the Prediction Threshold 

threshold = saved_data["threshold"]

# Step 4:
# Customer Information Section 

st.header("Enter Customer Information")


# STEP 4: CUSTOMER INPUT FORM

with st.form("Customer_Form"):

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming Tv",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=600.0
    )

    # SUBMIT BUTTON
    submit = st.form_submit_button(
        "Predict Customer Churn"
    )


# STEP 5: PREPARING CUSTOMER INFORMATION FOR PREDICTION

if submit:

    customer_data = pd.DataFrame({

        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]

    })


# Display Customer Information

    st.write("Customer Information")
    st.dataframe(customer_data)


    # Transform Customer Data
    customer_processed = preprocessor.transform(customer_data)

    # Make Prediction
    prediction = model.predict(customer_processed)
    
    # Calculate Prediction Probability
    probabilities = model.predict_proba(customer_processed)[0]
    
    # Get class positions
    classes = list(model.classes_)
    
    churn_index =  classes.index("Yes")
    stay_index = classes.index("No")
    
    # Calculate percentage
    churn_probability = probabilities[churn_index] * 100
    stay_probability = probabilities[stay_index] * 100

# Display Prediction

    st.markdown("""
        <h2 style="color:#c084fc; margin-top:35px;">
        🤖 AI Prediction Results
        </h2>
        <p style="color:#b8b5d1;">
            Your customer's churn analysis and prediction outcome.
        </p>
""", unsafe_allow_html=True)

    if prediction[0] == "Yes":
        st.markdown("""
    <div style="
        background-color:#351b2b;
        padding:25px;
        border-radius:12px;
        border-left:5px solid #ef4444;
    ">
        <h2 style="color:#f87171;">⚠️ High Attention Required</h2>
        <h3 style="color:white;">Customer Likely to Churn</h3>
        <p style="color:#d1d5db;">
        Our machine learning model predicts that this customer may leave the business.
        </p>
    </div>
    """, unsafe_allow_html=True)

    else:
        st.markdown("""
    <div style="
        background-color:#153329;
        padding:25px;
        border-radius:12px;
        border-left:5px solid #22c55e;
    ">
        <h2 style="color:#4ade80;">✅ Customer Retention</h2>
        <h3 style="color:white;">Customer Likely to Stay</h3>
        <p style="color:#d1d5db;">
        Our machine learning model predicts that this customer is likely to remain.
        </p>
    </div>
    """, unsafe_allow_html=True)
        
    # ==========================================
    # CUSTOMER PREDICTION VISUALIZATION
    # ==========================================

    st.markdown("### 📊 Customer Prediction Visualization")

    fig, ax = plt.subplots(figsize=(8, 4))

    categories = ["Churn Probability", "Retention Probability"]

    values = [churn_probability, stay_probability]

    bars = ax.bar(
        categories,
        values,
        color=["#c084fc", "#22d3ee"],
        width=0.5
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Probability (%)")

    ax.set_title("AI Customer Prediction Analysis")

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
        color="white"
    )

    ax.set_facecolor("#15132e")
    fig.patch.set_facecolor("#15132e")

    ax.tick_params(colors="white")

    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("#7047b8")

    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)
        
# Display Probabilities

    st.markdown("""
        <h2 style="color:#c084fc; margin-top:30px;">
            📊 Prediction Probability Analysis
        </h2>
        <p style="color:#b8b5d1;">
        Understand the likelihood of customer churn and retention.
        
        </p>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div style="
        background:#351b2b;
        padding:25px;
        border-radius:12px;
        border:1px solid #ef4444;
    ">
        <h3 style="color:#f87171;">Churn Probability</h3>
        <h1 style="color:white;">{churn_probability:.2f}%</h1>
        <p style="color:#d1d5db;">Likelihood of customer leaving</p>
    </div>
    """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="
        background:#153329;
        padding:25px;
        border-radius:12px;
        border:1px solid #22c55e;
    ">
        <h3 style="color:#4ade80;">Retention Probability</h3>
        <h1 style="color:white;">{stay_probability:.2f}%</h1>
        <p style="color:#d1d5db;">Likelihood of customer staying</p>
    </div>
    """, unsafe_allow_html=True)    
        
    # =================================
    # CUSTOMER RISK ASSESSMENT
    # =================================

    st.markdown("""
    <h2 style="color:#c084fc; margin-top:35px;">
    🎯 Customer Risk Assessment
    </h2>
    <p style="color:#b8b5d1;">
    Evaluate the customer's likelihood of leaving.
    </p>
    """, unsafe_allow_html=True)

    # Determine Customer Risk Level

    if churn_probability < 30:

        risk_level = "LOW RISK"
        risk_color = "#22c55e"
        risk_background = "#153329"
        risk_message = "This customer has a low likelihood of leaving."

    elif churn_probability <= 60:

        risk_level = "MEDIUM RISK"
        risk_color = "#facc15"
        risk_background = "#393016"
        risk_message = "This customer may require additional attention."

    else:

        risk_level = "HIGH RISK"
        risk_color = "#ef4444"
        risk_background = "#351b2b"
        risk_message = "This customer has a high likelihood of leaving."

    # Display Risk Assessment Card

    st.markdown(
        f"<div style='background:{risk_background}; padding:25px; border-radius:12px; border:1px solid {risk_color}; text-align:center;'>"
        f"<h2 style='color:{risk_color};'>{risk_level}</h2>"
        f"<h1 style='color:white;'>{churn_probability:.2f}%</h1>"
        f"<p style='color:#d1d5db;'>{risk_message}</p>"
        "</div>",
        unsafe_allow_html=True
    )
    
    # =====================================
    # SAVE CUSTOMER PREDICTION
    # =====================================

    prediction_record = {
        "Date & Time": datetime.now().strftime("%d-%m-%Y | %I:%M:%S %p"),
        "Prediction": "Churn" if prediction[0] == "Yes" else "Stay",
        "Churn Probability": round(churn_probability, 2),
        "Retention Probability": round(stay_probability, 2),
        "Risk Level": risk_level
    }

    st.session_state.prediction_history.append(prediction_record)
    
    # =================================
    # CUSTOMER RETENTION RECOMMENDATIONS
    # =================================

    st.markdown("""
    <h2 style="color:#c084fc; margin-top:35px;">
    💡 Customer Retention Recommendations
    </h2>
    <p style="color:#b8b5d1;">
    Recommended actions to improve customer retention.
    </p>
    """, unsafe_allow_html=True)

    if risk_level == "LOW RISK":

        recommendation = "Maintain regular communication with the customer."
        action = "Continue providing excellent customer service and loyalty rewards."

    elif risk_level == "MEDIUM RISK":

        recommendation = "Reach out to understand the customer's needs."
        action = "Consider personalised offers, discounts and satisfaction surveys."

    else:

        recommendation = "Prioritise this customer for immediate attention."
        action = "Contact the customer, investigate potential issues and offer suitable retention incentives."

    st.markdown(
        f"<div style='background:#15132e; padding:25px; border-radius:12px; border:1px solid #7047b8;'>"
        f"<h3 style='color:#c084fc;'>Recommended Strategy</h3>"
        f"<p style='color:white;'>{recommendation}</p>"
        f"<h3 style='color:#c084fc;'>Suggested Action</h3>"
        f"<p style='color:#b8b5d1;'>{action}</p>"
        "</div>",
        unsafe_allow_html=True
    )
    
    # =================================
    # CUSTOMER PREDICTION SUMMARY
    # =================================

    if prediction[0] == "Yes":
        prediction_status = "Likely to Churn"
    else:
        prediction_status = "Likely to Stay"

    st.markdown("""
    <h2 style="color:#c084fc; margin-top:35px;">
    📋 Customer Prediction Summary
    </h2>
    """, unsafe_allow_html=True)

    st.markdown(
        f"<div style='background:#15132e; padding:30px; border-radius:15px; border:1px solid #7047b8;'>"
        f"<h3 style='color:#c084fc;'>Analysis Report</h3>"
        f"<p style='color:white;'>Prediction Outcome: <b>{prediction_status}</b></p>"
        f"<p style='color:white;'>Churn Probability: <b>{churn_probability:.2f}%</b></p>"
        f"<p style='color:white;'>Retention Probability: <b>{stay_probability:.2f}%</b></p>"
        f"<p style='color:white;'>Customer Risk Level: <b>{risk_level}</b></p>"
        f"<p style='color:#b8b5d1;'>Recommended Strategy: {recommendation}</p>"
        "</div>",
        unsafe_allow_html=True
    )
    
    # =================================
    # DOWNLOAD CUSTOMER PREDICTION REPORT
    # =================================

    st.markdown("""
    <h2 style="color:#c084fc; margin-top:35px;">
    📥 Download Prediction Report
    </h2>
    <p style="color:#b8b5d1;">
    Export your customer analysis for future reference.
    </p>
    """, unsafe_allow_html=True)

    report_data = customer_data.copy()

    report_data["Prediction"] = prediction_status
    report_data["Churn Probability"] = f"{churn_probability:.2f}%"
    report_data["Retention Probability"] = f"{stay_probability:.2f}%"
    report_data["Risk Level"] = risk_level
    report_data["Recommendation"] = recommendation

    csv_report = report_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Customer Report",
        data=csv_report,
        file_name="ChurnAI_Customer_Report.csv",
        mime="text/csv"
    )
    
    # =====================================
# PREDICTION HISTORY DASHBOARD
# =====================================
st.markdown("---")

st.markdown("## 📊 Prediction History Dashboard")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    total_predictions = len(history_df)

    churn_count = (
        history_df["Prediction"] == "Churn"
    ).sum()

    stay_count = (
        history_df["Prediction"] == "Stay"
    ).sum()

    metric1, metric2, metric3 = st.columns(3)
    
    if st.button("🗑 Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

    with metric1:
        st.metric("Total Predictions", total_predictions)

    with metric2:
        st.metric("Predicted Churn", churn_count)

    with metric3:
        st.metric("Predicted Stay", stay_count)
    
else:
    st.info("No predictions have been made yet. Please enter customer information and submit for prediction.")  

# =====================================
# CHURNAI PDF REPORT GENERATOR
# =====================================


def generate_pdf_report(prediction_history):
    if not REPORTLAB_AVAILABLE:
        return None

    try:
        colors = importlib.import_module("reportlab.lib.colors")
        pagesizes = importlib.import_module("reportlab.lib.pagesizes")
        platypus = importlib.import_module("reportlab.platypus")
        styles_module = importlib.import_module("reportlab.lib.styles")
        units = importlib.import_module("reportlab.lib.units")

        SimpleDocTemplate = platypus.SimpleDocTemplate
        Paragraph = platypus.Paragraph
        Spacer = platypus.Spacer
        Table = platypus.Table
        TableStyle = platypus.TableStyle
        getSampleStyleSheet = styles_module.getSampleStyleSheet
        A4 = pagesizes.A4
        inch = units.inch

        buffer = BytesIO()
        document = SimpleDocTemplate(buffer, pagesize=A4)
        styles = getSampleStyleSheet()
        story = [
            Paragraph("ChurnAI Customer Analytics Report", styles["Title"]),
            Spacer(1, 0.25 * inch),
        ]

        if not prediction_history:
            story.append(Paragraph("No customer predictions have been recorded yet.", styles["BodyText"]))
        else:
            for index, record in enumerate(prediction_history, start=1):
                story.append(Paragraph(f"Customer Prediction {index}", styles["Heading2"]))

                if isinstance(record, dict):
                    table_data = [[str(key), str(value)] for key, value in record.items()]
                else:
                    table_data = [["Prediction", str(record)]]

                table = Table(table_data, colWidths=[2.2 * inch, 4.4 * inch])
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]))
                story.append(table)
                story.append(Spacer(1, 0.2 * inch))

        document.build(story)
        buffer.seek(0)
        return buffer
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None


if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

pdf_file = generate_pdf_report(st.session_state.prediction_history)

if pdf_file is not None:
    st.download_button(
        label="📄 Download Customer Analytics PDF",
        data=pdf_file,
        file_name="ChurnAI_Customer_Analytics_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )
else:
    st.warning("PDF reports are unavailable because the optional 'reportlab' package is not installed.")


# ==========================================
# ABOUT THE DEVELOPER
# ==========================================

st.markdown("""
<div style="text-align:center; margin-top:55px; margin-bottom:30px;">
    <h1 style="color:#c084fc;">Meet the Developer</h1>
    <p style="color:#b8b5d1;">
        The mind behind ChurnAI.
    </p>
</div>
""", unsafe_allow_html=True)


profile_col1, profile_col2 = st.columns([1, 2])


with profile_col2:
    with st.container(border=True):
        st.markdown(
            """
            <h1 style="
                background: linear-gradient(90deg, #c084fc, #818cf8, #22d3ee);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 34px;
                font-weight: 900;
                letter-spacing: 1px;
                text-align: center;
            ">
                ADUBASIM NONSO MIRACLE
            </h1>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div style="background-color:#2b1745; padding:12px; border-radius:10px; text-align:center;">
                <span style="color:#c084fc; font-size:20px; font-weight:bold;">
                    AI/ML ENGINEER ASPIRANT | DATA ANALYST
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### ✨ About Me")

        st.write(
            "I am passionate about Artificial Intelligence, "
            "Machine Learning and Data Analytics."
        )

        st.write(
            "I enjoy building intelligent applications "
            "that solve real-world problems and transform "
            "data into meaningful insights."
        )
        
        st.markdown("### 🚀 My Project Philosophy")

        st.write("""
        ChurnAI represents my commitment to continuous
        learning, innovation and developing practical
        Machine Learning solutions.
        """)

        st.markdown("### 🛠️ Technical Skills")

        skill1, skill2 = st.columns(2)
        
        with skill1:
            st.markdown("### 🐍 Python")
            st.progress(100)
            
            st.markdown("### 🤖 Machine Learning")
            st.progress(100)
        
        with skill2:
            st.markdown("### 📊 Data Analytics")
            st.progress(100)
            
            st.markdown("### ⚡ Streamlit")
            st.progress(100)

        st.markdown("### 🌐 Connect With Me")

        link1, link2 = st.columns(2)

        with link1:
            st.link_button(
                "💼 LinkedIn",
                "https://www.linkedin.com/in/nonsoadubasimtech",
                use_container_width=True
            )

        with link2:
            st.link_button(
                "💻 GitHub",
                "https://github.com/nonsoadubasim",
                use_container_width=True
            )
            
    st.markdown("---")
st.markdown(
    "<h4 style='text-align:center; color:#c084fc;'>"
    "Building Intelligent Solutions, One Project at a Time 🚀"
    "</h4>",
    unsafe_allow_html=True
)

# ==========================================
# PROJECT TITLE
# ==========================================

st.markdown("""
<h2 style="
    text-align: center;
    color: #c084fc;
">
    Customer Churn Prediction Dashboard
</h2>
""", unsafe_allow_html=True)

# ==========================================
# PREMIUM CHURNAI FOOTER
# ==========================================

st.markdown("---")

st.markdown("## ✦ ChurnAI")

st.subheader("Intelligent Customer Analytics Platform")

st.write("Turning Customer Data Into Intelligent Decisions.")

st.caption(
    "Powered by Machine Learning | Built with Python & Streamlit"
)

st.markdown("---")

st.markdown(
    "© 2026 ChurnAI. All Rights Reserved."
)

st.markdown(
    "❤ Designed & Developed by ADUBASIM NONSO MIRACLE"
)

st.markdown("### Welcome, and thank you for exploring ChurnAI!")
