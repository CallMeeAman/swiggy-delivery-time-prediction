import streamlit as st
import pandas as pd
import requests
import plotly.express as px

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

API_URL = "https://swiggy-delivery-time-prediction-h17h.onrender.com/predict"

API_HOME = "https://swiggy-delivery-time-prediction-h17h.onrender.com/"

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"


st.set_page_config(
    page_title="Swiggy | Delivery Intelligence",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    data = load_data()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101010;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #181818;
    border-right: 1px solid #303030;
}

section[data-testid="stSidebar"] * {
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: white;
}

p {
    color: #CCCCCC;
}

div[data-testid="stMetric"] {
    background-color: #1D1D1D;
    border: 1px solid #333333;
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #AAAAAA;
}

div[data-testid="stMetricValue"] {
    color: #FC8019;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #252525;
    color: white;
    border-radius: 8px;
}

.stButton button,
.stFormSubmitButton button {
    background-color: #FC8019;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #e66d0c;
    color: white;
}

hr {
    border-color: #333333;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# PLOTLY THEME
# ==========================================

def apply_dark_theme(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1D1D1D",
        plot_bgcolor="#1D1D1D",
        font=dict(color="white"),
        title_font=dict(color="#FC8019"),
        margin=dict(l=20, r=20, t=50, b=20)
    )

    return fig


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <h1 style="color:#FC8019; margin-bottom:0;">
        🍔 SWIGGY
    </h1>

    <p style="color:#999; font-size:12px; letter-spacing:2px;">
        DELIVERY INTELLIGENCE
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "🚀 Prediction",
            "📊 Data Insights",
            "ℹ️ About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <p style="color:#FC8019; font-size:12px;">
        CURRENT MODEL
    </p>

    <h4 style="color:white;">
        LightGBM Regressor
    </h4>

    <p style="color:#AAAAAA; font-size:12px;">
        Task: Regression<br>
        Feature Selection: Sequential Backward<br>
        Experiment Tracking: MLflow
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### API Status")

    try:
        response = requests.get(API_HOME, timeout=3)

        if response.status_code == 200:
            st.success("API Connected")
        else:
            st.error("API Unavailable")

    except requests.exceptions.RequestException:
        st.error("API Disconnected")

    st.markdown("---")

    st.markdown("""
    <p style="color:#777; font-size:11px;">
        Built with Python, MLflow, DVC,<br>
        FastAPI and Streamlit.
    </p>
    """, unsafe_allow_html=True)


# ==========================================
# DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.title("Delivery Intelligence Dashboard")

    st.markdown(
        "Monitor delivery patterns, order statistics and operational insights."
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(data):,}")

    col2.metric(
        "Average Delivery Time",
        f"{data['time_taken'].mean():.2f} min"
    )

    col3.metric(
        "Average Distance",
        f"{data['distance'].mean():.2f} km"
    )

    col4.metric(
        "Average Ratings",
        f"{data['ratings'].mean():.2f}/5"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Delivery Time Distribution")

        fig = px.histogram(
            data,
            x="time_taken",
            nbins=30,
            title="Distribution of Delivery Time"
        )

        fig.update_traces(marker_color="#FC8019")

        st.plotly_chart(
            apply_dark_theme(fig),
            use_container_width=True
        )

    with col2:

        st.subheader("Distance Distribution")

        fig = px.histogram(
            data,
            x="distance",
            nbins=30,
            title="Distribution of Delivery Distance"
        )

        fig.update_traces(marker_color="#FC8019")

        st.plotly_chart(
            apply_dark_theme(fig),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Orders by Traffic Conditions")

    traffic_counts = data["traffic"].value_counts().reset_index()
    traffic_counts.columns = ["Traffic", "Orders"]

    fig = px.bar(
        traffic_counts,
        x="Traffic",
        y="Orders",
        title="Distribution of Traffic Conditions",
        text="Orders"
    )

    fig.update_traces(marker_color="#FC8019")

    st.plotly_chart(
        apply_dark_theme(fig),
        use_container_width=True
    )


# ==========================================
# PREDICTION PAGE
# ==========================================

elif page == "🚀 Prediction":

    st.title("Delivery Time Prediction")

    st.markdown(
        "Enter delivery details to estimate the expected delivery time."
    )

    st.markdown("---")

    with st.form("prediction_form"):

        # Delivery information

        st.subheader("1. Delivery Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            age = st.number_input(
                "Delivery Partner Age",
                min_value=18,
                max_value=60,
                value=25
            )

            ratings = st.number_input(
                "Delivery Partner Rating",
                min_value=1.0,
                max_value=5.0,
                value=4.5,
                step=0.1
            )

        with col2:

            distance = st.number_input(
                "Delivery Distance (km)",
                min_value=0.0,
                value=5.2,
                step=0.1
            )

            pickup_time_minutes = st.number_input(
                "Pickup Time (minutes)",
                min_value=0.0,
                value=5.0,
                step=0.5
            )

        with col3:

            multiple_deliveries = st.selectbox(
                "Multiple Deliveries",
                [0, 1, 2, 3]
            )

            is_weekend = st.selectbox(
                "Is Weekend?",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        st.markdown("---")

        # Environmental conditions

        st.subheader("2. Environmental Conditions")

        col1, col2, col3 = st.columns(3)

        with col1:

            weather = st.selectbox(
                "Weather",
                [
                    "cloudy",
                    "fog",
                    "sandstorms",
                    "stormy",
                    "sunny",
                    "windy"
                ]
            )

            traffic = st.selectbox(
                "Traffic",
                ["high", "jam", "low", "medium"]
            )

        with col2:

            festival = st.selectbox(
                "Festival",
                ["no", "yes"]
            )

            city_type = st.selectbox(
                "City Type",
                ["metropolitian", "semi-urban", "urban"]
            )

        with col3:

            vehicle_condition = st.selectbox(
                "Vehicle Condition",
                [0, 1, 2]
            )

            order_time_of_day = st.selectbox(
                "Order Time",
                ["afternoon", "evening", "morning", "night"]
            )

        st.markdown("---")

        # Order information

        st.subheader("3. Order Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            type_of_order = st.selectbox(
                "Type of Order",
                ["buffet", "drinks", "meal", "snack"]
            )

        with col2:

            type_of_vehicle = st.selectbox(
                "Type of Vehicle",
                ["electric_scooter", "motorcycle", "scooter"]
            )

        with col3:

            distance_type = st.selectbox(
                "Distance Category",
                ["long", "medium", "short", "very_long"]
            )

        st.markdown("---")

        submit = st.form_submit_button(
            "Predict Delivery Time",
            use_container_width=True
        )

    # ======================================
    # PREDICTION PROCESS
    # ======================================

    if submit:

        input_data = {
            "age": age,
            "ratings": ratings,
            "weather": weather,
            "traffic": traffic,
            "vehicle_condition": vehicle_condition,
            "type_of_order": type_of_order,
            "type_of_vehicle": type_of_vehicle,
            "multiple_deliveries": multiple_deliveries,
            "festival": festival,
            "city_type": city_type,
            "is_weekend": is_weekend,
            "pickup_time_minutes": pickup_time_minutes,
            "order_time_of_day": order_time_of_day,
            "distance": distance,
            "distance_type": distance_type
        }

        st.markdown("---")

        try:

            # Animated loading status

            with st.status(
                "Preparing your delivery prediction...",
                expanded=True
            ) as status:

                st.write("Preparing delivery information...")

                st.write("Connecting to the prediction API...")

                response = requests.post(
                    API_URL,
                    json=input_data,
                    timeout=60
                )

                if response.status_code == 200:

                    result = response.json()

                    prediction = result["predicted_delivery_time"]

                    status.update(
                        label="Prediction generated successfully!",
                        state="complete",
                        expanded=False
                    )

                else:

                    status.update(
                        label="Prediction failed",
                        state="error",
                        expanded=True
                    )

                    st.error(
                        f"API Error: {response.status_code} - {response.text}"
                    )

                    prediction = None

            # Display prediction

            if prediction is not None:

                st.markdown("---")

                with st.container(border=True):

                    st.caption("🟠 ESTIMATED DELIVERY TIME")

                    st.metric(
                        label="Predicted Delivery Time",
                        value=f"{prediction:.2f} minutes"
                    )

                    st.caption(
                        "Powered by the LightGBM Regression Model"
                    )

                st.success("Your prediction is ready!")

        except requests.exceptions.Timeout:

            st.error(
                "The prediction is taking longer than expected. "
                "Please try again."
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Unable to connect to the prediction API. "
                "Make sure your FastAPI server is running."
            )

        except requests.exceptions.RequestException as e:

            st.error(f"Request failed: {e}")


# ==========================================
# DATA INSIGHTS PAGE
# ==========================================

elif page == "📊 Data Insights":

    st.title("Data Insights")

    st.markdown(
        "Explore relationships between delivery time and different features."
    )

    st.markdown("---")

    st.subheader("Traffic vs Delivery Time")

    fig = px.box(
        data,
        x="traffic",
        y="time_taken",
        title="Delivery Time Across Traffic Conditions"
    )

    st.plotly_chart(
        apply_dark_theme(fig),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Weather vs Delivery Time")

    fig = px.box(
        data,
        x="weather",
        y="time_taken",
        title="Delivery Time Across Weather Conditions"
    )

    st.plotly_chart(
        apply_dark_theme(fig),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Vehicle Type vs Delivery Time")

    fig = px.box(
        data,
        x="type_of_vehicle",
        y="time_taken",
        title="Delivery Time Across Vehicle Types"
    )

    st.plotly_chart(
        apply_dark_theme(fig),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        use_container_width=True
    )


# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "ℹ️ About":

    st.title("About the Project")

    st.markdown("""
    ## Swiggy Delivery Time Prediction

    This project aims to predict food delivery time based on
    delivery partner details, environmental conditions,
    order information and delivery distance.

    The objective is to build a machine learning system
    that estimates delivery time using historical delivery data.
    """)

    st.markdown("---")

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        **Machine Learning**

        - Python
        - Pandas
        - Scikit-learn
        - LightGBM
        """)

    with col2:

        st.markdown("""
        **MLOps**

        - DVC
        - MLflow
        - Joblib
        """)

    with col3:

        st.markdown("""
        **Deployment**

        - FastAPI
        - Streamlit
        - Plotly
        """)

    st.markdown("---")

    st.subheader("Project Architecture")

    st.code("""
Raw Dataset
     |
     v
Data Cleaning
     |
     v
Processed Dataset
     |
     v
Model Training
     |
     v
LightGBM Pipeline
     |
     v
Model Evaluation
     |
     v
FastAPI Backend
     |
     v
Streamlit Frontend
     |
     v
Delivery Time Prediction
    """, language="text")

    st.markdown("---")

    st.subheader("Project Highlights")

    st.markdown("""
    - End-to-end machine learning workflow.
    - Data preprocessing and feature selection.
    - LightGBM regression model.
    - Experiment tracking using MLflow.
    - Pipeline versioning using DVC.
    - REST API built using FastAPI.
    - Interactive frontend using Streamlit.
    """)

    st.markdown("---")

    st.markdown("""
    <p style="text-align:center; color:#777; font-size:12px;">
        SWIGGY DELIVERY INTELLIGENCE
        <br>
        Machine Learning Project
    </p>
    """, unsafe_allow_html=True)
