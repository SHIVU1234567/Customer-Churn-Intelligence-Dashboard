
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "churn_pipeline.pkl"

FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

# ============================================================
# 2. PROFESSIONAL THEME - LARGER TEXT AND BUTTONS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 17px !important;
}

.stApp {
    background: #f4f7fb;
    color: #17243a;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1600px;
    padding: 1.6rem 2.2rem 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101d35 0%, #1b3558 100%);
}

[data-testid="stSidebar"] * {
    color: #edf4ff;
    font-size: 16px;
}

/* SUCCESS MESSAGE FIX */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #e8f5e9 !important;
    border: 1px solid #b7dfc0 !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] *,
[data-testid="stSidebar"] [data-testid="stAlert"] p,
[data-testid="stSidebar"] [data-testid="stAlert"] div,
[data-testid="stSidebar"] [data-testid="stAlert"] span {
    color: #14532d !important;
    opacity: 1 !important;
}

/* SIDEBAR INPUTS */

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input {
    background: white !important;
    color: #14233c !important;
}

/* HEADINGS */

h1 {
    color: #142b4a;
    font-weight: 800;
    font-size: 36px !important;
}

h2 {
    color: #193b61;
    font-weight: 700;
    font-size: 29px !important;
}

h3 {
    color: #193b61;
    font-weight: 700;
    font-size: 24px !important;
}

h4 {
    font-size: 21px !important;
}

/* NORMAL TEXT */

p, label, li, .stMarkdown, .stCaption {
    font-size: 17px !important;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e4eaf2;
    border-radius: 15px;
    padding: 20px 21px;
    box-shadow: 0 5px 18px rgba(20,43,74,.055);
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-weight: 600;
    font-size: 16px !important;
}

[data-testid="stMetricValue"] {
    color: #173b63 !important;
    font-weight: 800;
    font-size: 29px !important;
}

[data-testid="stMetricDelta"] {
    font-size: 15px !important;
}

/* CHARTS */

div[data-testid="stPlotlyChart"] {
    background: white;
    border: 1px solid #e6ecf3;
    border-radius: 14px;
    padding: 8px;
}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 700;
    font-size: 17px !important;
    min-height: 50px !important;
    padding: 12px 24px !important;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-1px);
}

/* INPUT FIELDS */

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    font-size: 17px !important;
    min-height: 45px !important;
}

/* DROPDOWN AND SELECTBOX */

.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    font-size: 17px !important;
}

/* RADIO BUTTONS AND CHECKBOXES */

.stRadio label,
.stCheckbox label {
    font-size: 16px !important;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    font-size: 16px !important;
}

/* HERO BANNER */

.hero {
    padding: 25px 28px;
    border-radius: 17px;
    color: white;
    background: linear-gradient(110deg, #142b4a, #24558a);
    margin-bottom: 18px;
}

.hero h1 {
    color: white !important;
    margin: 0;
    font-size: 36px !important;
}

.hero p {
    color: #dbeafe !important;
    margin-top: 9px;
    font-size: 17px !important;
}

/* INFO MESSAGES */

[data-testid="stAlert"] {
    font-size: 16px !important;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding: 1rem;
    }

    h1, .hero h1 {
        font-size: 28px !important;
    }

    h2 {
        font-size: 24px !important;
    }

    .hero {
        padding: 18px;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATASET LOADING
# ============================================================

DATASET_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

POSSIBLE_DATA_PATHS = [
    APP_DIR / DATASET_NAME,
    APP_DIR / "data" / DATASET_NAME
]

DATA_PATH = next(
    (path for path in POSSIBLE_DATA_PATHS if path.exists()),
    None
)


@st.cache_data
def load_dataset(file):
    data = pd.read_csv(file)

    required_columns = FEATURES + ["Churn"]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    data["MonthlyCharges"] = pd.to_numeric(
        data["MonthlyCharges"], errors="coerce"
    )

    data["tenure"] = pd.to_numeric(
        data["tenure"], errors="coerce"
    )

    data["SeniorCitizen"] = pd.to_numeric(
        data["SeniorCitizen"], errors="coerce"
    )

    data["TotalCharges"] = data["TotalCharges"].fillna(
        data["TotalCharges"].median()
    )

    data["Churn"] = (
        data["Churn"].astype(str).str.strip().str.title()
    )

    return data


if DATA_PATH is not None:
    try:
        df = load_dataset(str(DATA_PATH))
        st.sidebar.success("Dataset loaded successfully")
    except Exception as error:
        st.error(f"Dataset loading failed: {error}")
        st.stop()

else:
    st.warning(
        "Dataset CSV was not found. Upload the Telco customer CSV "
        "to use the dashboard."
    )

    uploaded_file = st.file_uploader(
        "Upload customer churn dataset",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info(
            "Upload the WA_Fn-UseC_-Telco-Customer-Churn.csv file "
            "to continue."
        )
        st.stop()

    try:
        df = load_dataset(uploaded_file)
    except Exception as error:
        st.error(f"Dataset loading failed: {error}")
        st.stop()


# ============================================================
# 4. MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model(path):
    return joblib.load(path)


model = None
model_error = None

if MODEL_PATH.exists():
    try:
        model = load_model(str(MODEL_PATH))
    except Exception as error:
        model_error = str(error)

if model is None:
    st.sidebar.warning("Prediction model unavailable")
    if model_error:
        st.sidebar.caption(model_error)
else:
    st.sidebar.success("Prediction model loaded")


def get_churn_index():
    """Identify the positive churn class from model.classes_."""

    if not hasattr(model, "classes_"):
        raise ValueError(
            "The model does not expose classes_. "
            "Check your saved model pipeline."
        )

    classes = list(model.classes_)

    for index, label in enumerate(classes):
        normalized = str(label).strip().lower()

        if normalized in ["1", "1.0", "yes", "true", "churn"]:
            return index

    for index, label in enumerate(classes):
        normalized = str(label).strip().lower()

        if normalized in ["no", "false", "0", "0.0", "stay"]:
            if len(classes) == 2:
                return 1 - index

    raise ValueError(
        f"Could not identify churn class. Model classes: {classes}"
    )


def predict_probabilities(input_data):
    if model is None:
        raise RuntimeError("Machine Learning model is unavailable.")

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "The model does not support predict_proba()."
        )

    probabilities = model.predict_proba(input_data[FEATURES])
    churn_index = get_churn_index()

    return probabilities[:, churn_index]


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

NAV_ITEMS = {
    "Executive Overview": "🏠",
    "Customer Analytics": "📈",
    "Churn Prediction": "🧠",
    "Customer Segmentation": "👥",
    "Reports & Downloads": "📥"
}


def money(value):
    return f"₹{value:,.0f}"


def style_chart(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Inter, sans-serif",
            color="#334155",
            size=14
        ),
        margin=dict(l=25, r=25, t=55, b=25),
        legend_title_text=""
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#edf1f6",
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=False,
        zeroline=False
    )

    return fig


def metric_row(data):
    total = len(data)
    churned = int((data["Churn"] == "Yes").sum())
    retained = total - churned

    churn_rate = (
        churned / total * 100 if total else 0
    )

    revenue = data["MonthlyCharges"].sum()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Retention Rate", f"{100-churn_rate:.2f}%")
    c5.metric("Monthly Revenue", money(revenue))

    return {
        "total": total,
        "churned": churned,
        "retained": retained,
        "churn_rate": churn_rate,
        "revenue": revenue
    }


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:14px 8px 18px">
        <div style="font-size:34px">📊</div>
        <div style="font-size:23px;font-weight:800;color:white">
            Churn Intelligence
        </div>
        <div style="font-size:14px;color:#b9cbe3;margin-top:5px">
            CUSTOMER ANALYTICS PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        list(NAV_ITEMS.keys()),
        format_func=lambda x: f"{NAV_ITEMS[x]}  {x}"
    )

    st.markdown("---")

    st.caption("DATA SOURCE")
    st.write(f"**{len(df):,}** customer records")

    st.caption("MODEL STATUS")

    if model is not None:
        st.success("Model ready")
    else:
        st.warning("Model unavailable")

    st.caption("Customer Churn Intelligence • v2.0")


# ============================================================
# 7. PAGE HEADER
# ============================================================

st.markdown(
    f"""
    <div class="hero">
        <h1>{NAV_ITEMS[page]} {page}</h1>
        <p>
        Telecom customer retention, churn insights
        and machine learning predictions
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 8. EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    summary = metric_row(df)

    st.markdown("### Business performance at a glance")

    left, right = st.columns([1, 1.35])

    with left:

        churn_counts = (
            df["Churn"]
            .value_counts()
            .rename_axis("Customer Status")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            churn_counts,
            names="Customer Status",
            values="Customers",
            hole=0.68,
            color="Customer Status",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        fig.update_traces(
            textinfo="percent+label",
            marker=dict(
                line=dict(color="white", width=3)
            )
        )

        fig.add_annotation(
            text=f"{summary['churn_rate']:.1f}%<br><sup>Churn</sup>",
            showarrow=False,
            font=dict(size=22, color="#173b63")
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        by_contract = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            by_contract,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            text_auto=True,
            title="Customer churn by contract type",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    a, b = st.columns(2)

    with a:

        tenure_df = df.copy()

        tenure_df["Tenure Group"] = pd.cut(
            tenure_df["tenure"],
            bins=[-1, 12, 24, 48, 60, 100],
            labels=["0–12", "13–24", "25–48", "49–60", "61–72"]
        )

        tenure_churn = (
            tenure_df.groupby(
                ["Tenure Group", "Churn"],
                observed=False
            )
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            tenure_churn,
            x="Tenure Group",
            y="Customers",
            color="Churn",
            barmode="stack",
            title="Customer tenure distribution",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with b:

        pay = (
            df.groupby(["PaymentMethod", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            pay,
            x="Customers",
            y="PaymentMethod",
            color="Churn",
            barmode="group",
            orientation="h",
            title="Churn by payment method",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("### Key business observations")

    contract_rate = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    payment_rate = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    tenure_df = df.copy()

    tenure_df["TenureBand"] = pd.cut(
        tenure_df["tenure"],
        [-1, 12, 24, 48, 100],
        labels=[
            "0–12 months",
            "13–24 months",
            "25–48 months",
            "49+ months"
        ]
    )

    tenure_rate = (
        tenure_df.groupby("TenureBand", observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    x1, x2, x3 = st.columns(3)

    x1.info(
        f"Highest-churn contract: {contract_rate.index[0]} "
        f"({contract_rate.iloc[0]:.1f}%)"
    )

    x2.info(
        f"Highest-churn payment: {payment_rate.index[0]} "
        f"({payment_rate.iloc[0]:.1f}%)"
    )

    x3.info(
        f"Highest-churn tenure: {tenure_rate.idxmax()} "
        f"({tenure_rate.max():.1f}%)"
    )


# ============================================================
# 9. CUSTOMER ANALYTICS
# ============================================================

elif page == "Customer Analytics":

    st.markdown("### Filter customer population")

    f1, f2, f3 = st.columns(3)

    contract_options = sorted(df["Contract"].dropna().unique())
    internet_options = sorted(df["InternetService"].dropna().unique())
    gender_options = sorted(df["gender"].dropna().unique())

    with f1:
        contracts = st.multiselect(
            "Contract",
            contract_options,
            default=contract_options
        )

    with f2:
        internet = st.multiselect(
            "Internet Service",
            internet_options,
            default=internet_options
        )

    with f3:
        genders = st.multiselect(
            "Gender",
            gender_options,
            default=gender_options
        )

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internet)
        & df["gender"].isin(genders)
    ]

    st.caption(
        f"Showing {len(filtered):,} of {len(df):,} customers"
    )

    metric_row(filtered)

    c1, c2 = st.columns(2)

    with c1:

        churn_gender = (
            filtered.groupby(["gender", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            churn_gender,
            x="gender",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Churn by gender",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with c2:

        internet_churn = (
            filtered.groupby(["InternetService", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            internet_churn,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Churn by internet service",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    c3, c4 = st.columns(2)

    with c3:

        fig = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            nbins=24,
            barmode="overlay",
            opacity=0.78,
            title="Tenure distribution by churn",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with c4:

        fig = px.box(
            filtered,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly charges by churn",
            color_discrete_map={
                "Yes": "#ef5350",
                "No": "#18a66a"
            }
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("### Filtered customer records")

    display_cols = [
        "customerID",
        "gender",
        "tenure",
        "Contract",
        "InternetService",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    st.dataframe(
        filtered[display_cols],
        use_container_width=True,
        hide_index=True,
        height=400
    )


# ============================================================
# 10. CHURN PREDICTION
# ============================================================

elif page == "Churn Prediction":

    if model is None:

        st.error(
            "The trained model could not be loaded. "
            "Check models/churn_pipeline.pkl."
        )

        if model_error:
            st.caption(model_error)

        st.stop()

    st.markdown(
        "Enter customer information to estimate churn probability."
    )

    with st.form("prediction_form"):

        st.markdown("#### Personal information")

        p1, p2, p3, p4 = st.columns(4)

        with p1:
            gender = st.selectbox("Gender", ["Male", "Female"])

        with p2:
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with p3:
            partner = st.selectbox("Partner", ["Yes", "No"])

        with p4:
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        st.markdown("#### Services")

        s1, s2, s3 = st.columns(3)

        with s1:

            phone = st.selectbox("Phone Service", ["Yes", "No"])

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with s2:

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with s3:

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

        submitted = st.form_submit_button(
            "🔍 Predict customer churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet_service,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }], columns=FEATURES)

        try:

            probability = float(
                predict_probabilities(customer)[0]
            )

            stay = 1 - probability

            if probability >= 0.70:

                risk = "HIGH RISK"
                color = "#dc4545"

                actions = [
                    "Contact the customer promptly.",
                    "Review service issues and complaints.",
                    "Consider a suitable retention offer.",
                    "Schedule a customer-success follow-up."
                ]

            elif probability >= 0.40:

                risk = "MEDIUM RISK"
                color = "#d28a22"

                actions = [
                    "Check customer satisfaction.",
                    "Explain loyalty benefits.",
                    "Monitor customer service interactions."
                ]

            else:

                risk = "LOW RISK"
                color = "#15976a"

                actions = [
                    "Maintain service quality.",
                    "Continue regular engagement.",
                    "Review retention during future interactions."
                ]

            st.divider()

            st.markdown("### Prediction result")

            k1, k2, k3 = st.columns(3)

            k1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            k2.metric(
                "Stay Probability",
                f"{stay * 100:.2f}%"
            )

            k3.metric(
                "Risk Category",
                risk
            )

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={
                        "suffix": "%",
                        "font": {
                            "size": 30,
                            "color": "#173b63"
                        }
                    },
                    title={
                        "text": "Estimated churn probability"
                    },
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {
                                "range": [0, 40],
                                "color": "#d9f2e7"
                            },
                            {
                                "range": [40, 70],
                                "color": "#fff0d5"
                            },
                            {
                                "range": [70, 100],
                                "color": "#fde0e0"
                            }
                        ]
                    }
                )
            )

            g1, g2 = st.columns(2)

            with g1:

                st.plotly_chart(
                    style_chart(gauge, 300),
                    use_container_width=True
                )

            with g2:

                st.markdown(
                    f"#### <span style='color:{color}'>{risk}</span>",
                    unsafe_allow_html=True
                )

                st.write("Suggested retention actions")

                for action in actions:
                    st.write(f"• {action}")

            st.markdown("#### Customer profile")

            st.dataframe(
                customer.T.rename(
                    columns={0: "Customer value"}
                ),
                use_container_width=True
            )

            result = customer.copy()

            result["Churn Probability (%)"] = round(
                probability * 100, 2
            )

            result["Stay Probability (%)"] = round(
                stay * 100, 2
            )

            result["Risk Category"] = risk

            st.download_button(
                "⬇️ Download prediction CSV",
                result.to_csv(index=False).encode("utf-8"),
                file_name="customer_churn_prediction.csv",
                mime="text/csv"
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ============================================================
# 11. CUSTOMER SEGMENTATION
# ============================================================

elif page == "Customer Segmentation":

    st.markdown(
        "### Identify customers who may need retention attention"
    )

    if model is None:

        st.warning(
            "Model unavailable. Showing actual historical "
            "churn status instead of predicted risk."
        )

        seg = df.copy()

        seg["Risk Segment"] = np.where(
            seg["Churn"] == "Yes",
            "Previously Churned",
            "Currently Retained"
        )

        risk_field = "Risk Segment"

    else:

        if st.button(
            "Run churn scoring for all customers",
            type="primary"
        ):

            with st.spinner(
                "Calculating customer churn probabilities..."
            ):

                scored = df.copy()

                scored["Churn Probability"] = (
                    predict_probabilities(scored[FEATURES])
                )

                scored["Risk Segment"] = pd.cut(
                    scored["Churn Probability"],
                    bins=[-0.001, 0.40, 0.70, 1.001],
                    labels=[
                        "Low Risk",
                        "Medium Risk",
                        "High Risk"
                    ]
                ).astype(str)

                st.session_state["scored_customers"] = scored

        if "scored_customers" in st.session_state:

            seg = st.session_state["scored_customers"].copy()
            risk_field = "Risk Segment"

        else:

            st.info(
                "Click the button above to calculate "
                "risk scores for all customers."
            )

            st.stop()

    counts = (
        seg[risk_field]
        .value_counts()
        .rename_axis("Segment")
        .reset_index(name="Customers")
    )

    c1, c2 = st.columns([1, 1.2])

    with c1:

        fig = px.pie(
            counts,
            names="Segment",
            values="Customers",
            hole=0.62,
            title="Customer segments"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with c2:

        if "Churn Probability" in seg:

            fig = px.histogram(
                seg,
                x="Churn Probability",
                color="Risk Segment",
                nbins=25,
                title="Predicted churn probability distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:

            st.info(
                "Model-based probability distribution is "
                "available when model scoring is enabled."
            )

    st.markdown("### Customer segment details")

    if "Churn Probability" in seg:

        seg["Churn Probability (%)"] = (
            seg["Churn Probability"] * 100
        ).round(2)

        display = seg.sort_values(
            "Churn Probability",
            ascending=False
        )

        cols = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn Probability (%)",
            "Risk Segment"
        ]

    else:

        display = seg

        cols = [
            "customerID",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "Churn",
            "Risk Segment"
        ]

    selected_segment = st.multiselect(
        "Show segments",
        sorted(display[risk_field].dropna().unique()),
        default=sorted(display[risk_field].dropna().unique())
    )

    display = display[
        display[risk_field].isin(selected_segment)
    ]

    st.dataframe(
        display[cols],
        use_container_width=True,
        hide_index=True,
        height=400
    )

    st.download_button(
        "⬇️ Download segmentation data",
        display[cols].to_csv(index=False).encode("utf-8"),
        file_name="customer_segmentation.csv",
        mime="text/csv"
    )


# ============================================================
# 12. REPORTS AND DOWNLOADS
# ============================================================

elif page == "Reports & Downloads":

    st.markdown("### Export customer analytics")

    summary_df = pd.DataFrame({
        "Metric": [
            "Total Customers",
            "Churned Customers",
            "Retained Customers",
            "Churn Rate (%)",
            "Retention Rate (%)",
            "Average Monthly Charges",
            "Total Monthly Charges"
        ],

        "Value": [
            len(df),
            int((df["Churn"] == "Yes").sum()),
            int((df["Churn"] == "No").sum()),
            round((df["Churn"] == "Yes").mean() * 100, 2),
            round((df["Churn"] == "No").mean() * 100, 2),
            round(df["MonthlyCharges"].mean(), 2),
            round(df["MonthlyCharges"].sum(), 2)
        ]
    })

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "⬇️ Download executive summary",
            summary_df.to_csv(index=False).encode("utf-8"),
            file_name="churn_executive_summary.csv",
            mime="text/csv",
            use_container_width=True
        )

    with c2:

        st.download_button(
            "⬇️ Download customer dataset",
            df.to_csv(index=False).encode("utf-8"),
            file_name="customer_churn_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("### Data quality overview")

    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [
            int(df[col].isna().sum())
            for col in df.columns
        ],
        "Data Type": [
            str(df[col].dtype)
            for col in df.columns
        ]
    })

    st.dataframe(
        quality,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Report generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}"
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Customer Churn Intelligence | "
    "Built with Python, Streamlit, Pandas, Plotly "
    "and Scikit-learn."
)
