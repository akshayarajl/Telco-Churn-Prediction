import streamlit as st
import pandas as pd
import pickle


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Telco Insights | Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS - USER FRIENDLY BLUE THEME
# ==========================================

st.markdown("""
<style>

/* Overall application */
.stApp {
    background: #F4F7FB;
    color: #263445;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings and text */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #173B63 !important;
    font-weight: 700;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: #344054;
}

[data-testid="stCaptionContainer"] {
    color: #667085 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #173B63;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #D7E3F0 !important;
}

/* Sidebar navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.08);
    border-radius: 9px;
    padding: 10px 12px;
    margin-bottom: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.18);
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.25);
}

/* Form and containers */
div[data-testid="stForm"],
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
}

div[data-testid="stForm"] {
    padding: 22px;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #FFFFFF;
    border-color: #D0D5DD;
    border-radius: 8px;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: #2563A6;
    color: #FFFFFF !important;
    border: 1px solid #2563A6;
    border-radius: 9px;
    font-weight: 600;
    min-height: 44px;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #173B63;
    border-color: #173B63;
    color: #FFFFFF !important;
}

/* Green Generate Churn Prediction button */
div[data-testid="stFormSubmitButton"] button {
    background: #198754 !important;
    border-color: #198754 !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #157347 !important;
    border-color: #157347 !important;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 17px;
}

div[data-testid="stMetricValue"] {
    color: #173B63 !important;
    font-weight: 700;
}

div[data-testid="stMetricLabel"] {
    color: #667085 !important;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
[data-testid="stMain"] hr {
    border-color: #E2E8F0;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

/* Progress bar */
.stProgress > div > div > div > div {
    background-color: #2563A6;
}

/* Small section labels */
.section-note {
    color: #667085;
    font-size: 0.92rem;
}

/* Prediction result message */
div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #D9DDE3 !important;
}

div[data-testid="stAlert"] p {
    color: #000000 !important;
}

/* Customer View Details section */
div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D9DDE3 !important;
    border-radius: 10px;
}

div[data-testid="stExpander"] summary {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

div[data-testid="stExpander"] summary span,
div[data-testid="stExpander"] p {
    color: #000000 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL FILES
# ==========================================

try:
    with open("model/churn_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("model/performance.pkl", "rb") as file:
        performance = pickle.load(file)

    with open("model/scaler.pkl", "rb") as file:
        sc = pickle.load(file)

    with open("model/columns.pkl", "rb") as file:
        columns = pickle.load(file)

except FileNotFoundError as e:
    st.error(f"Model file not found: {e}")
    st.info("Please make sure the model folder contains all four required .pkl files.")
    st.stop()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:
    st.markdown("# TELECO INSIGHTS 📊")
    st.caption("Customer Analytics Platform")
    st.divider()

    page = st.radio(
        "DASHBOARD",
        [
            "Churn Prediction",
            "Model Insights",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("Telco Customer Churn Dataset")


# ==========================================
# 5. REUSABLE PAGE HEADER
# ==========================================

def page_header(title, subtitle):
    st.title(title)
    st.write(subtitle)
    st.divider()


# ==========================================
# 6. CHURN PREDICTION PAGE
# ==========================================

if page == "Churn Prediction":

    page_header(
        "CUSTOMER CHURN PREDICTION",
        "Enter customer details to estimate whether the customer is likely to leave the telecom service."
    )

    st.subheader("Customer Information")
    st.caption("Complete the sections below. Then select Generate Prediction.")

    with st.form("customer_form"):

        # PERSONAL INFORMATION
        st.markdown("### 01  Personal Information")
        st.caption("Basic details about the customer.")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                ["No", "Yes"]
            )

        with col2:
            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

        st.divider()

        # SUBSCRIPTION INFORMATION
        st.markdown("### 02  Subscription Information")
        st.caption("Details about the customer's telecom plan.")

        col1, col2 = st.columns(2)

        with col1:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12,
                help="Number of months the customer has been with the company."
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with col2:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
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

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        st.divider()

        # ADDITIONAL SERVICES
        st.markdown("### 03  Additional Services")
        st.caption("Select the services currently used by the customer.")

        col1, col2 = st.columns(2)

        with col1:
            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes", "No internet service"]
            )

        with col2:
            tech_support = st.selectbox(
                "Tech Support",
                ["No", "Yes", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes", "No internet service"]
            )

        st.divider()

        # BILLING INFORMATION
        st.markdown("### 04  Billing Information")
        st.caption("Enter the customer's billing amounts.")

        col1, col2 = st.columns(2)

        with col1:
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

        with col2:
            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=1.0
            )

        st.divider()

        submit = st.form_submit_button(
            "Generate Churn Prediction →",
            use_container_width=True
        )

    # PREDICTION LOGIC
    if submit:

        customer = pd.DataFrame({
            "gender": [gender],
            "SeniorCitizen": [
                1 if senior_citizen == "Yes" else 0
            ],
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

        # ONE-HOT ENCODING
        customer_encoded = pd.get_dummies(customer)

        # MATCH TRAINING COLUMNS
        customer_encoded = customer_encoded.reindex(
            columns=columns,
            fill_value=0
        )

        # SCALING
        customer_encoded[
            ["tenure", "MonthlyCharges", "TotalCharges"]
        ] = sc.transform(
            customer_encoded[
                ["tenure", "MonthlyCharges", "TotalCharges"]
            ]
        )

        # MODEL PREDICTION
        prediction = model.predict(customer_encoded)[0]

        churn_probability = (
            model.predict_proba(customer_encoded)[0][1] * 100
        )

        # DISPLAY RESULTS
        st.divider()
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )
            st.progress(churn_probability / 100)

        with col2:
            st.metric(
                "Prediction",
                "Churn" if prediction == 1 else "No Churn"
            )

        if prediction == 1:
            st.error(
                "This customer is predicted to churn. "
                "Consider reviewing their service experience "
                "and retention needs."
            )
        else:
            st.success(
                "This customer is predicted not to churn "
                "based on the provided information."
            )

        with st.expander("View Customer Details"):
            st.dataframe(
                customer,
                use_container_width=True,
                hide_index=True
            )


# ==========================================
# 7. MODEL INSIGHTS PAGE
# ==========================================

elif page == "Model Insights":

    page_header(
        "Model Insights",
        "Explore how the selected Logistic Regression model performed during evaluation."
    )

    st.subheader("Selected Model")
    st.markdown("### Logistic Regression")
    st.caption("The evaluation metrics below are loaded from the saved performance file.")

    st.divider()

    st.subheader("Performance Overview")
    st.write("These four metrics summarize different aspects of the model's classification performance.")

    col1, col2, col3, col4 = st.columns(4)

    metric_items = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1 Score", "F1 Score")
    ]

    for column, (label, key) in zip([col1, col2, col3, col4], metric_items):
        column.metric(label, f"{performance[key] * 100:.2f}%")

    metric_chart = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Score (%)": [
            performance["Accuracy"] * 100,
            performance["Precision"] * 100,
            performance["Recall"] * 100,
            performance["F1 Score"] * 100
        ]
    }).set_index("Metric")

    st.markdown("#### Metric Comparison")
    st.bar_chart(metric_chart, y="Score (%)")
    st.divider()

    st.subheader("Confusion Matrix")
    st.write("The confusion matrix compares the actual class with the class predicted by the model.")

    cm_values = performance["Confusion Matrix"]
    cm = pd.DataFrame(
        cm_values,
        index=["Actual: No Churn", "Actual: Churn"],
        columns=["Predicted: No Churn", "Predicted: Churn"]
    )

    st.dataframe(
        cm.style.background_gradient(cmap="Blues"),
        use_container_width=True
    )

    if len(cm_values) == 2 and all(len(row) == 2 for row in cm_values):
        tn, fp = cm_values[0]
        fn, tp = cm_values[1]

        st.markdown("#### Confusion Matrix Breakdown")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Negative", f"{tn:,}")
        c2.metric("False Positive", f"{fp:,}")
        c3.metric("False Negative", f"{fn:,}")
        c4.metric("True Positive", f"{tp:,}")

    with st.expander("Understand the Evaluation Metrics"):
        st.markdown("""
        - **Accuracy:** The proportion of all predictions that were correct.
        - **Precision:** Of the customers predicted to churn, the proportion who actually churned.
        - **Recall:** Of the customers who actually churned, the proportion correctly identified by the model.
        - **F1 Score:** The harmonic mean of precision and recall.
        - **True Negative:** A customer who did not churn and was correctly predicted not to churn.
        - **False Positive:** A customer who did not churn but was predicted to churn.
        - **False Negative:** A customer who churned but was predicted not to churn.
        - **True Positive:** A customer who churned and was correctly predicted to churn.
        """)

    st.info(
        "For customer churn prediction, recall is especially useful because it shows "
        "how many customers who actually churned were identified by the model."
    )


# ==========================================
# 8. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    page_header(
        "About the Project",
        "A Machine Learning approach to understanding and predicting telecom customer churn."
    )

    st.subheader("Project Overview")

    st.write(
        "Customer churn refers to customers discontinuing the services "
        "provided by a company. This project uses Machine Learning "
        "techniques to predict whether a telecom customer is likely "
        "to leave the service."
    )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        "The main objective is to identify customers who may churn, "
        "allowing businesses to understand customer behaviour and "
        "plan suitable customer retention strategies."
    )

    st.divider()

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", "7,043")
    col2.metric("Original Features", "21")
    col3.metric("Target Variable", "Churn")

    st.markdown("#### Target Classes")

    col1, col2 = st.columns(2)

    with col1:
        st.info("No — Customer stays")

    with col2:
        st.warning("Yes — Customer churns")

    st.divider()

    st.subheader("Machine Learning Algorithms")

    algorithms = [
        "Logistic Regression",
        "K-Nearest Neighbors (KNN)",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ]

    col1, col2 = st.columns(2)

    for index, algorithm in enumerate(algorithms):
        if index < 3:
            col1.markdown(f"• **{algorithm}**")
        else:
            col2.markdown(f"• **{algorithm}**")

    st.divider()

    st.subheader("Selected Model")

    st.markdown("### Logistic Regression")

    st.write(
        "Logistic Regression was selected based on its F1 Score "
        "among the evaluated models."
    )

    st.divider()

    st.subheader("Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Programming & Data Processing**

        - Python
        - Pandas
        - NumPy
        """)

    with col2:
        st.markdown("""
        **Machine Learning & Deployment**

        - Scikit-learn
        - Streamlit
        - Pickle
        """)

    st.divider()

    st.caption(
        "Telco Customer Churn Prediction | Machine Learning Project"
    )
