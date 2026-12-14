# app.py
# Loan Approval Prediction Dashboard
# Run: streamlit run app.py

from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown(
    """
<style>
    .stApp { background: #14264d; }
    [data-testid="stSidebar"] { background: #101b35; }
    [data-testid="stSidebar"] * { color: #f4f7ff !important; }
    .hero {
        padding: 28px 30px; border-radius: 18px; color: white;
        background: linear-gradient(110deg, #14264d, #2457a6 65%, #3478c9);
        margin-bottom: 22px;
    }
    .hero h1 { color: white; margin: 0; font-size: 2.1rem; }
    .hero p { color: #e4edff; margin: 8px 0 0; }
    div[data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 14px;
        border: 1px solid #e6eaf2; box-shadow: 0 3px 12px #162b4d0a;
    }
    .section-title { color: #14264d; font-weight: 700; font-size: 1.15rem; }
    .result-approved {
        padding: 18px; border-radius: 14px; background: #e7f8ef;
        border: 1px solid #a8e5c1; color: #12663b; font-size: 1.2rem;
        font-weight: 700;
    }
    .result-rejected {
        padding: 18px; border-radius: 14px; background: #fff0f0;
        border: 1px solid #f3b8b8; color: #a32929; font-size: 1.2rem;
        font-weight: 700;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.sidebar.title("🏦 Loan Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Predict Loan", "Dataset Explorer", "Model Performance"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Finance Capstone Project • Loan Status Classification")

# ---------- Load data ----------
DEFAULT_FILE = Path(__file__).with_name("LoanData.csv")


@st.cache_data
def load_data(file_bytes=None):
    if file_bytes is not None:
        from io import BytesIO

        frame = pd.read_csv(BytesIO(file_bytes))
    else:
        if not DEFAULT_FILE.exists():
            return None
        frame = pd.read_csv(DEFAULT_FILE)
    return frame


df = pd.read_csv("LoanData.csv")

if df is None:
    st.error(
        "LoanData(1).csv was not found. Put it in the same folder as app.py, or upload the CSV in the sidebar."
    )
    st.stop()

required = {
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
    "Loan_Status",
}
missing = required - set(df.columns)
if missing:
    st.error(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    st.stop()


# ---------- Prepare features and train model ----------
def prepare_features(frame):
    x = frame.drop(columns=["Loan_Status", "Loan_ID"], errors="ignore").copy()
    x["TotalIncome"] = pd.to_numeric(
        x["ApplicantIncome"], errors="coerce"
    ) + pd.to_numeric(x["CoapplicantIncome"], errors="coerce")
    x = x.drop(columns=["ApplicantIncome", "CoapplicantIncome"], errors="ignore")
    x["Dependents"] = x["Dependents"].replace({"3+": "3"})
    return x


X = prepare_features(df)
y = df["Loan_Status"].astype(str).str.strip().str.title()
valid = y.isin(["Approved", "Rejected"])
X, y = X.loc[valid], y.loc[valid]

numeric_features = ["Dependents", "TotalIncome", "LoanAmount", "Loan_Amount_Term"]
categorical_features = [
    "Gender",
    "Married",
    "Education",
    "Self_Employed",
    "Credit_History",
    "Property_Area",
]

numeric_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
categorical_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)
preprocessor = ColumnTransformer(
    [
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)

model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_split=4,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)

stratify_y = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=stratify_y
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# ---------- Header ----------
st.markdown(
    """
<div class="hero">
  <h1>Loan Approval Prediction</h1>
  <p>Analyze applicant information, explore loan trends, and estimate loan approval status.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Pages ----------
if page == "Dashboard":
    st.subheader("Project Overview")
    approved = int((y == "Approved").sum())
    rejected = int((y == "Rejected").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Applications", f"{len(df):,}")
    c2.metric("Approved", f"{approved:,}")
    c3.metric("Rejected", f"{rejected:,}")
    c4.metric("Test Accuracy", f"{accuracy:.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Loan Status Distribution")
        status_counts = (
            y.value_counts().rename_axis("Loan Status").reset_index(name="Applications")
        )
        fig = px.pie(
            status_counts,
            names="Loan Status",
            values="Applications",
            hole=0.58,
            color="Loan Status",
            color_discrete_map={"Approved": "#20a675", "Rejected": "#e45b66"},
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Applications by Property Area")
        area = df["Property_Area"].fillna("Unknown").value_counts().reset_index()
        area.columns = ["Property Area", "Applications"]
        fig = px.bar(
            area,
            x="Property Area",
            y="Applications",
            color="Property Area",
            text_auto=True,
        )
        fig.update_layout(showlegend=False, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Recent Dataset Records")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

elif page == "Predict Loan":
    st.subheader("Check Applicant Eligibility")
    st.write(
        "Enter applicant details below. The model will estimate the likely loan status."
    )

    with st.form("loan_prediction_form"):
        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        with b:
            self_employed = st.selectbox("Self Employed", ["No", "Yes"])
            applicant_income = st.number_input(
                "Applicant Income (₹ / month)", min_value=0, value=50000, step=1000
            )
            coapplicant_income = st.number_input(
                "Co-applicant Income (₹ / month)", min_value=0, value=0, step=1000
            )
            loan_amount = st.number_input(
                "Loan Amount (in thousands)", min_value=1.0, value=150.0, step=5.0
            )
        with c:
            loan_term = st.selectbox(
                "Loan Term (months)", [360, 300, 240, 180, 120, 60]
            )
            credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])
            property_area = st.selectbox(
                "Property Area", ["Urban", "Semi Urban", "Rural"]
            )
        submitted = st.form_submit_button(
            "Predict Loan Status", type="primary", use_container_width=True
        )

    if submitted:
        applicant = pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Married": married,
                    "Dependents": dependents,
                    "Education": education,
                    "Self_Employed": self_employed,
                    "ApplicantIncome": applicant_income,
                    "CoapplicantIncome": coapplicant_income,
                    "LoanAmount": loan_amount,
                    "Loan_Amount_Term": loan_term,
                    "Credit_History": 1 if credit_history.startswith("Good") else 0,
                    "Property_Area": property_area,
                }
            ]
        )
        applicant_x = prepare_features(applicant)
        result = model.predict(applicant_x)[0]
        probability = model.predict_proba(applicant_x)[0]
        classes = list(model.named_steps["classifier"].classes_)
        confidence = float(probability[classes.index(result)])

        if result == "Approved":
            st.markdown(
                f'<div class="result-approved">✓ Predicted Status: {result}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-rejected">✕ Predicted Status: {result}</div>',
                unsafe_allow_html=True,
            )
        st.metric("Model confidence for this prediction", f"{confidence:.1%}")
        st.caption(
            "This is a machine-learning estimate, not an actual lending decision or guarantee."
        )

elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer")
    q1, q2 = st.columns(2)
    with q1:
        status_filter = st.multiselect(
            "Loan Status", sorted(y.unique()), default=sorted(y.unique())
        )
    with q2:
        area_options = sorted(df["Property_Area"].dropna().astype(str).unique())
        area_filter = st.multiselect(
            "Property Area", area_options, default=area_options
        )
    view = df.copy()
    view = view[view["Loan_Status"].astype(str).str.title().isin(status_filter)]
    view = view[view["Property_Area"].astype(str).isin(area_filter)]
    st.caption(f"Showing {len(view):,} records")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered data",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="filtered_loan_data.csv",
        mime="text/csv",
    )
    st.markdown("#### Missing Values")
    missing_df = df.isna().sum().rename("Missing Values").reset_index()
    missing_df.columns = ["Column", "Missing Values"]
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

elif page == "Model Performance":
    st.subheader("Model Evaluation")
    st.metric("Hold-out Test Accuracy", f"{accuracy:.2%}")
    st.caption("Random Forest classifier • 80/20 train-test split • random_state=42")
    cm = confusion_matrix(y_test, predictions, labels=["Rejected", "Approved"])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Rejected", "Actual Approved"],
        columns=["Predicted Rejected", "Predicted Approved"],
    )
    st.markdown("#### Confusion Matrix")
    st.dataframe(cm_df, use_container_width=True)
    st.markdown("#### Classification Report")
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)
    st.info(
        "The model is trained when the app starts. Results may differ from the notebook's Decision Tree model."
    )
