from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# Project Directory
root = Path(__file__).resolve().parent

# Page Configuration
st.set_page_config(
    page_title="E-commerce Purchase Prediction",
    page_icon="🛒",
    layout="wide"
)

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        root / "data/online_shoppers_intention.csv"
    ).drop_duplicates().reset_index(drop=True)


# Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load(root / "models/ecommerce_model.pkl")


df = load_data()

saved = load_model()
model = saved["model"]

results = pd.read_csv(root / "models/model_results.csv")

# Application Title
st.title("🛒 E-commerce Purchase Prediction")
st.caption("Data Analytics | Unit V – Predictive Analytics")

# Sidebar Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Data Analysis",
        "Model Performance",
        "Purchase Prediction"
    ]
)

# Overview
if page == "Overview":

    st.header("Dataset Overview")

    total_sessions = len(df)
    purchased = int(df["Revenue"].sum())
    not_purchased = total_sessions - purchased
    conversion_rate = purchased / total_sessions * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Sessions", f"{total_sessions:,}")
    col2.metric("Purchased", f"{purchased:,}")
    col3.metric("Not Purchased", f"{not_purchased:,}")
    col4.metric("Conversion Rate", f"{conversion_rate:.2f}%")

    st.subheader("About the Project")

    st.write(
        "This project analyses online customer browsing "
        "behaviour and predicts whether a customer will "
        "make a purchase using predictive analytics."
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().round(4), width="stretch")

    st.subheader("Dataset Information")

    information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(information, width="stretch")

    st.markdown(
        "[Original Dataset Source – UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)"
    )

# Exploratory Data Analysis
elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    charts = {
        "Customer Purchase Distribution":
            "purchase_distribution.png",

        "Monthly Conversion Rate":
            "monthly_conversion.png",

        "Visitor Type and Weekend Analysis":
            "visitor_analysis.png",

        "Product Browsing Duration":
            "browsing_duration.png",

        "Correlation Heatmap":
            "correlation_heatmap.png"
    }

    for title, filename in charts.items():

        st.subheader(title)

        image_path = root / "visualizations" / filename

        if image_path.exists():
            st.image(str(image_path))
        else:
            st.warning(f"Chart not found: {filename}")

        st.divider()

# Model Performance
elif page == "Model Performance":

    st.header("Model Evaluation and Comparison")

    st.subheader("Performance Metrics")

    st.dataframe(
        results.round(4),
        width="stretch",
        hide_index=True
    )

    st.success("Selected Model: " + saved["name"])

    st.caption(
        "The model was selected using cross-validation "
        "F1-score on the training data."
    )

    st.subheader("Confusion Matrices")

    cm_path = root / "visualizations/confusion_matrix.png"

    if cm_path.exists():
        st.image(str(cm_path))

    st.subheader("Model Performance Comparison")

    comparison_path = (
        root / "visualizations/model_comparison.png"
    )

    if comparison_path.exists():
        st.image(str(comparison_path))

    st.subheader("Evaluation Metrics")

    st.write("""
    - **Accuracy:** Overall correct predictions.
    - **Precision:** Correct purchase predictions among predicted purchases.
    - **Recall:** Ability to identify actual purchases.
    - **F1-Score:** Balance between precision and recall.
    - **Confusion Matrix:** Correct and incorrect classification counts.
    """)

# Purchase Prediction
elif page == "Purchase Prediction":

    st.header("Predict Customer Purchase")

    st.write("Enter the customer browsing details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            administrative = st.number_input(
                "Administrative Pages",
                min_value=0,
                value=3
            )

            informational = st.number_input(
                "Informational Pages",
                min_value=0,
                value=2
            )

            product_related = st.number_input(
                "Product Pages Visited",
                min_value=0,
                value=45
            )

            duration = st.number_input(
                "Product Browsing Duration (Seconds)",
                min_value=0.0,
                value=1800.0
            )

        with col2:

            bounce = st.number_input(
                "Bounce Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.01,
                step=0.01
            )

            exit_rate = st.number_input(
                "Exit Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.02,
                step=0.01
            )

            visitor = st.selectbox(
                "Visitor Type",
                [
                    "Returning_Visitor",
                    "New_Visitor",
                    "Other"
                ]
            )

            weekend = st.selectbox(
                "Weekend",
                ["Yes", "No"]
            )

        submitted = st.form_submit_button(
            "Predict Purchase",
            width="stretch"
        )

    if submitted:

        customer = pd.DataFrame({
            "Administrative": [administrative],
            "Informational": [informational],
            "ProductRelated": [product_related],
            "ProductRelated_Duration": [duration],
            "BounceRates": [bounce],
            "ExitRates": [exit_rate],
            "VisitorType": [visitor],
            "Weekend": [weekend == "Yes"]
        })

        prediction = model.predict(customer)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The customer is likely to make a purchase.")
        else:
            st.warning("The customer is unlikely to make a purchase.")

        st.write("Model Used:", saved["name"])

        st.subheader("Entered Customer Details")
        st.dataframe(customer, width="stretch")

        st.caption(
            "This prediction is based on historical browsing "
            "data and is intended for academic purposes."
        )

# Sidebar Footer
st.sidebar.divider()

st.sidebar.caption("E-commerce Purchase Prediction")
st.sidebar.caption("Data Analytics – ALOE503A")
st.sidebar.caption("Unit V – Predictive Analytics")
st.sidebar.caption("Academic Year 2026–27")