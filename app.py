import streamlit as st
import pandas as pd
import plotly.express as px

from database import (
    create_tables,
    save_detection_run,
    get_detection_history,
)
from auth import register_user, login_user
from utils.detection import load_fraud_model, detect_fraud

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Create tables when the app starts.
create_tables()


# =====================================================
# 2. SESSION STATE
# =====================================================

DEFAULT_STATE = {
    "user": None,
    "results": None,
    "evaluation": None,
}

for key, default_value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
    }

    section[data-testid="stSidebar"] {
        background-color: #111b30;
    }

    h1, h2, h3 {
        color: #a5a0ff !important;
    }

    div[data-testid="stMetric"] {
        background-color: #17243a;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #293c58;
    }

    .stButton button {
        background-color: #665cff;
        color: white;
        border-radius: 8px;
        border: none;
        min-height: 42px;
        font-weight: 600;
    }

    .stButton button:hover {
        background-color: #827aff;
        color: white;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #293c58;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# 4. DATA AND MODEL LOADING
# =====================================================

@st.cache_data
def load_dataset():
    """Load the credit-card transaction dataset."""
    return pd.read_csv("data/creditcard.csv")


@st.cache_resource
def get_model():
    """Load the trained autoencoder, scaler and threshold."""
    return load_fraud_model()


# =====================================================
# 5. AUTHENTICATION PAGE
# =====================================================

def authentication_page():

    st.markdown(
        """
        <h1 style='text-align:center; color:#8b83ff;'>
            🛡️ FraudGuard AI
        </h1>
        <p style='text-align:center; color:#94a3b8;'>
            Intelligent Fraud Detection Platform
        </p>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.3, 1])

    with col2:
        choice = st.radio(
            "Welcome",
            ["Login", "Sign Up"],
            horizontal=True,
        )

        if choice == "Sign Up":
            st.subheader("Create Your Account")

            with st.form("signup_form"):
                fullname = st.text_input("Full Name")
                email = st.text_input("Email Address")
                phone = st.text_input("Phone Number")
                password = st.text_input("Password", type="password")
                confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                )

                submitted = st.form_submit_button(
                    "Create Account",
                    use_container_width=True,
                )

                if submitted:
                    if not all([
                        fullname.strip(),
                        email.strip(),
                        password,
                        confirm,
                    ]):
                        st.error("Please complete all required fields.")

                    elif "@" not in email or "." not in email:
                        st.error("Enter a valid email address.")

                    elif password != confirm:
                        st.error("Passwords do not match.")

                    elif len(password) < 8:
                        st.error(
                            "Password must contain at least 8 characters."
                        )

                    else:
                        success, message = register_user(
                            fullname.strip(),
                            email.strip(),
                            phone.strip(),
                            password,
                        )

                        if success:
                            st.success(message)
                            st.info(
                                "Your account is ready. Please log in."
                            )
                        else:
                            st.error(message)

        else:
            st.subheader("Welcome Back")

            with st.form("login_form"):
                email = st.text_input("Email Address")
                password = st.text_input("Password", type="password")

                submitted = st.form_submit_button(
                    "Login",
                    use_container_width=True,
                )

                if submitted:
                    user = login_user(email.strip(), password)

                    if user:
                        st.session_state.user = user
                        st.session_state.results = None
                        st.session_state.evaluation = None
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")


# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def get_current_user_id(user):
    """Return the authenticated user's database ID."""
    return int(user["id"])


def format_history_for_display(history_df):
    """Create a clean display version of detection history."""
    display_df = history_df.copy()

    display_df["detection_rate"] = pd.to_numeric(
        display_df["detection_rate"],
        errors="coerce",
    ).fillna(0)

    display_df["Detection Rate"] = display_df[
        "detection_rate"
    ].map(lambda value: f"{value:.2f}%")

    display_df["Status"] = display_df[
        "suspicious_transactions"
    ].apply(
        lambda value: (
            "Anomalies Flagged"
            if int(value) > 0
            else "No Anomalies Flagged"
        )
    )

    display_df["Detection Date"] = pd.to_datetime(
        display_df["detection_date"],
        errors="coerce",
    ).dt.strftime("%d %b %Y, %I:%M %p")

    display_df = display_df.rename(
        columns={
            "total_transactions": "Total Transactions",
            "suspicious_transactions": "Suspicious Transactions",
        }
    )

    return display_df[
        [
            "Total Transactions",
            "Suspicious Transactions",
            "Detection Rate",
            "Detection Date",
            "Status",
        ]
    ]


# =====================================================
# 7. MAIN APPLICATION
# =====================================================

def dashboard():

    user = st.session_state.user
    user_id = get_current_user_id(user)

    # ---------------- SIDEBAR ----------------

    with st.sidebar:
        st.markdown(
            """
            <h2 style='color:#8b83ff !important;'>
                🛡️ FraudGuard AI
            </h2>
            """,
            unsafe_allow_html=True,
        )

        st.write(f"Welcome, **{user['fullname']}**")
        st.caption("AI-powered financial security")
        st.divider()

        page = st.radio(
            "MAIN MENU",
            [
                "Dashboard",
                "Fraud Detection",
                "Model Evaluation",
                "Detection History",
                "Transactions",
                "Profile",
            ],
            key="main_navigation",
        )

        st.divider()

        if st.button("Logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.results = None
            st.session_state.evaluation = None
            st.rerun()

    # =================================================
    # 8. DASHBOARD PAGE
    # =================================================

    if page == "Dashboard":

        st.title("Fraud Detection Dashboard")
        st.caption(
            "AI-powered transaction monitoring and analytics"
        )

        try:
            df = load_dataset()

            if st.session_state.results is None:
                total = len(df)
                known_fraud = int(df["Class"].sum())
                normal = total - known_fraud

                c1, c2, c3 = st.columns(3)

                c1.metric("Total Transactions", f"{total:,}")
                c2.metric("Known Fraud Labels", f"{known_fraud:,}")
                c3.metric("Normal Transactions", f"{normal:,}")

                st.info(
                    "Run AI fraud detection to generate anomaly predictions."
                )
                st.caption(
                    "Known fraud labels are dataset statistics, "
                    "not model predictions."
                )

            else:
                results = st.session_state.results
                total = len(results)
                suspicious = int(results["Prediction"].sum())
                normal = total - suspicious
                detection_rate = (
                    suspicious / total * 100 if total else 0
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Transactions", f"{total:,}")
                c2.metric("Normal Transactions", f"{normal:,}")
                c3.metric("Suspicious Transactions", f"{suspicious:,}")
                c4.metric("Anomaly Flag Rate", f"{detection_rate:.2f}%")

                st.divider()

                col1, col2 = st.columns(2)

                with col1:
                    fig = px.pie(
                        names=["Normal", "Suspicious"],
                        values=[normal, suspicious],
                        hole=0.6,
                        title="Transaction Classification",
                    )
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="#0b1120",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.histogram(
                        results,
                        x="Amount",
                        color="Prediction",
                        nbins=40,
                        title="Transaction Amount Distribution",
                        labels={"Prediction": "Anomaly Flag"},
                    )
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="#0b1120",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                st.subheader("Recent Suspicious Transactions")
                suspicious_df = results[
                    results["Prediction"] == 1
                ].head(10)

                st.dataframe(
                    suspicious_df,
                    use_container_width=True,
                )

        except Exception as error:
            st.error(f"Dashboard error: {error}")

    # =================================================
    # 9. FRAUD DETECTION PAGE
    # =================================================

    elif page == "Fraud Detection":

        st.title("AI Fraud Detection")
        st.caption(
            "Unsupervised anomaly detection using Autoencoders"
        )

        st.warning(
            "Predictions indicate unusual transaction patterns. "
            "They are not confirmed fraud."
        )

        st.markdown("### Run transaction analysis")

        if st.button("Run AI Fraud Detection"):

            with st.spinner(
                "Autoencoder is analyzing transactions..."
            ):
                try:
                    df = load_dataset()
                    model, scaler, threshold = get_model()

                    # Remove the Class label before model prediction.
                    features = df.drop(columns=["Class"])

                    predictions, errors = detect_fraud(
                        features,
                        model,
                        scaler,
                        threshold,
                    )

                    results = features.copy()
                    results["Reconstruction_Error"] = errors
                    results["Prediction"] = predictions
                    results["Status"] = [
                        "Suspicious" if int(value) == 1 else "Normal"
                        for value in predictions
                    ]

                    # Save the completed run to the logged-in user's history.
                    total_transactions = len(results)
                    suspicious_count = int(
                        results["Prediction"].sum()
                    )

                    save_detection_run(
                        user_id,
                        total_transactions,
                        suspicious_count,
                    )

                    st.session_state.results = results
                    st.success(
                        "Detection completed and saved to Detection History."
                    )
                    st.rerun()

                except Exception as error:
                    st.error(f"Detection failed: {error}")

        # Display current detection results.
        if st.session_state.results is not None:

            results = st.session_state.results
            suspicious = results[
                results["Prediction"] == 1
            ]

            total = len(results)
            count = len(suspicious)
            rate = count / total * 100 if total else 0

            st.divider()
            st.subheader("Detection Results")

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Transactions", f"{total:,}")
            c2.metric("Flagged Transactions", f"{count:,}")
            c3.metric("Flag Rate", f"{rate:.2f}%")

            st.subheader("Suspicious Transactions")
            st.dataframe(
                suspicious.head(500),
                use_container_width=True,
            )

            st.download_button(
                label="Download Fraud Alerts CSV",
                data=suspicious.to_csv(index=False),
                file_name="fraudguard_alerts.csv",
                mime="text/csv",
            )

    # =================================================
    # 10. MODEL EVALUATION PAGE
    # =================================================

    elif page == "Model Evaluation":

        st.title("Model Performance Evaluation")
        st.caption(
            "Evaluate the Autoencoder using held-out labelled data."
        )

        st.warning(
            "Fraud labels are used only for evaluation, "
            "never for training or threshold selection."
        )

        if st.button("Evaluate Autoencoder"):

            with st.spinner("Evaluating model performance..."):
                try:
                    df = load_dataset()
                    X = df.drop(columns=["Class"])
                    y = df["Class"]

                    _, X_test, _, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.20,
                        random_state=42,
                        stratify=y,
                    )

                    model, scaler, threshold = get_model()

                    predictions, errors = detect_fraud(
                        X_test,
                        model,
                        scaler,
                        threshold,
                    )

                    report = classification_report(
                        y_test,
                        predictions,
                        output_dict=True,
                        zero_division=0,
                    )

                    cm = confusion_matrix(
                        y_test,
                        predictions,
                        labels=[0, 1],
                    )

                    st.session_state.evaluation = {
                        "report": report,
                        "matrix": cm,
                        "threshold": threshold,
                        "predictions": predictions,
                        "y_test": y_test.to_numpy(),
                    }

                    st.success("Model evaluation completed!")

                except Exception as error:
                    st.error(f"Evaluation failed: {error}")

        if st.session_state.evaluation is not None:

            evaluation = st.session_state.evaluation
            report = evaluation["report"]
            cm = evaluation["matrix"]
            fraud_metrics = report["1"]

            st.divider()
            st.subheader("Performance Metrics")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Precision",
                f"{fraud_metrics['precision']:.4f}",
            )
            c2.metric(
                "Recall",
                f"{fraud_metrics['recall']:.4f}",
            )
            c3.metric(
                "F1 Score",
                f"{fraud_metrics['f1-score']:.4f}",
            )
            c4.metric(
                "Accuracy",
                f"{report['accuracy']:.4f}",
            )

            st.divider()
            st.subheader("Fraud Detection Results")

            true_positives = int(cm[1, 1])
            false_negatives = int(cm[1, 0])
            false_positives = int(cm[0, 1])
            true_negatives = int(cm[0, 0])

            c1, c2 = st.columns(2)
            c1.metric("Known Fraud Caught", true_positives)
            c2.metric("Fraud Cases Missed", false_negatives)

            c1, c2 = st.columns(2)
            c1.metric("False Alerts", false_positives)
            c2.metric("Correct Normal Predictions", true_negatives)

            st.subheader("Confusion Matrix")

            matrix_df = pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Fraud"],
                columns=["Predicted Normal", "Predicted Fraud"],
            )

            fig = px.imshow(
                matrix_df,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Actual vs Predicted",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Classification Report")
            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True,
            )

            st.info(
                "Reconstruction error threshold: "
                f"{evaluation['threshold']:.6f}"
            )

            st.download_button(
                "Download Evaluation Report",
                data=report_df.to_csv(),
                file_name="fraudguard_evaluation.csv",
                mime="text/csv",
            )

    # =================================================
    # 11. DETECTION HISTORY PAGE
    # =================================================

    elif page == "Detection History":

        st.title("Detection History")
        st.caption(
            "Review the AI fraud detection runs saved to your account."
        )

        st.divider()

        try:
            # The database function returns only this user's records.
            history = get_detection_history(user_id)

            if not history:
                st.info(
                    "No detection history found. "
                    "Run AI Fraud Detection to create your first report."
                )

            else:
                history_df = pd.DataFrame(history)

                required_columns = {
                    "id",
                    "total_transactions",
                    "suspicious_transactions",
                    "detection_rate",
                    "detection_date",
                }

                missing_columns = (
                    required_columns - set(history_df.columns)
                )

                if missing_columns:
                    st.error(
                        "Detection history data is missing expected "
                        f"columns: {', '.join(sorted(missing_columns))}"
                    )

                else:
                    history_df["total_transactions"] = pd.to_numeric(
                        history_df["total_transactions"],
                        errors="coerce",
                    ).fillna(0)

                    history_df["suspicious_transactions"] = pd.to_numeric(
                        history_df["suspicious_transactions"],
                        errors="coerce",
                    ).fillna(0)

                    history_df["detection_rate"] = pd.to_numeric(
                        history_df["detection_rate"],
                        errors="coerce",
                    ).fillna(0)

                    history_df["detection_date"] = pd.to_datetime(
                        history_df["detection_date"],
                        errors="coerce",
                    )

                    # Summary metrics for this user's saved runs.
                    total_runs = len(history_df)
                    total_transactions = int(
                        history_df["total_transactions"].sum()
                    )
                    total_suspicious = int(
                        history_df["suspicious_transactions"].sum()
                    )
                    overall_rate = (
                        total_suspicious / total_transactions * 100
                        if total_transactions else 0
                    )

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Detection Runs", f"{total_runs:,}")
                    c2.metric(
                        "Transactions Analyzed",
                        f"{total_transactions:,}",
                    )
                    c3.metric(
                        "Suspicious Transactions",
                        f"{total_suspicious:,}",
                    )

                    st.metric(
                        "Overall Anomaly Flag Rate",
                        f"{overall_rate:.2f}%",
                    )

                    st.divider()
                    st.subheader("Filter Detection Reports")

                    valid_dates = history_df[
                        "detection_date"
                    ].dropna()

                    filtered_df = history_df.copy()

                    if not valid_dates.empty:
                        min_date = valid_dates.min().date()
                        max_date = valid_dates.max().date()

                        date_col1, date_col2 = st.columns(2)

                        with date_col1:
                            start_date = st.date_input(
                                "Start Date",
                                value=min_date,
                                min_value=min_date,
                                max_value=max_date,
                                key="history_start_date",
                            )

                        with date_col2:
                            end_date = st.date_input(
                                "End Date",
                                value=max_date,
                                min_value=min_date,
                                max_value=max_date,
                                key="history_end_date",
                            )

                        if start_date > end_date:
                            st.error(
                                "Start date cannot be after end date."
                            )
                            filtered_df = history_df.iloc[0:0].copy()
                        else:
                            filtered_df = history_df[
                                history_df["detection_date"].dt.date.between(
                                    start_date,
                                    end_date,
                                )
                            ].copy()

                    st.divider()
                    st.subheader("Previous Detection Reports")

                    if filtered_df.empty:
                        st.warning(
                            "No reports found for the selected date range."
                        )

                    else:
                        display_df = format_history_for_display(
                            filtered_df
                        )

                        st.dataframe(
                            display_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.divider()
                        st.subheader("Individual Detection Report")

                        report_ids = filtered_df["id"].astype(int).tolist()

                        selected_id = st.selectbox(
                            "Select a report",
                            report_ids,
                            format_func=lambda report_id: (
                                f"Report #{report_id} — "
                                + str(
                                    filtered_df.loc[
                                        filtered_df["id"] == report_id,
                                        "detection_date",
                                    ].iloc[0].strftime(
                                        "%d %b %Y, %I:%M %p"
                                    )
                                )
                            ),
                        )

                        selected_report = filtered_df[
                            filtered_df["id"] == selected_id
                        ].iloc[0]

                        r1, r2, r3 = st.columns(3)

                        r1.metric(
                            "Total Transactions",
                            f"{int(selected_report['total_transactions']):,}",
                        )
                        r2.metric(
                            "Suspicious Transactions",
                            f"{int(selected_report['suspicious_transactions']):,}",
                        )
                        r3.metric(
                            "Detection Rate",
                            f"{float(selected_report['detection_rate']):.2f}%",
                        )

                        st.write(
                            "**Detection Date:**",
                            selected_report["detection_date"].strftime(
                                "%d %B %Y, %I:%M %p"
                            ),
                        )

                        if int(
                            selected_report["suspicious_transactions"]
                        ) > 0:
                            st.warning(
                                "Anomalies were flagged in this run. "
                                "They are not confirmed fraud and should "
                                "be reviewed."
                            )
                        else:
                            st.success(
                                "No anomalies were flagged in this run."
                            )

                        # Build a one-row CSV for the selected saved summary.
                        individual_report = pd.DataFrame(
                            [
                                {
                                    "Report ID": int(selected_report["id"]),
                                    "Total Transactions": int(
                                        selected_report["total_transactions"]
                                    ),
                                    "Suspicious Transactions": int(
                                        selected_report[
                                            "suspicious_transactions"
                                        ]
                                    ),
                                    "Detection Rate (%)": round(
                                        float(
                                            selected_report["detection_rate"]
                                        ),
                                        2,
                                    ),
                                    "Detection Date": (
                                        selected_report["detection_date"]
                                        .strftime("%Y-%m-%d %H:%M:%S")
                                    ),
                                }
                            ]
                        )

                        st.download_button(
                            "Download Individual Report",
                            data=individual_report.to_csv(index=False),
                            file_name=(
                                f"FraudGuard_Report_{selected_id}.csv"
                            ),
                            mime="text/csv",
                        )

                        # Download all filtered history rows.
                        export_df = filtered_df.drop(
                            columns=["user_id"],
                            errors="ignore",
                        ).copy()

                        export_df["detection_date"] = (
                            export_df["detection_date"].astype(str)
                        )

                        st.download_button(
                            "Download All Detection Reports",
                            data=export_df.to_csv(index=False),
                            file_name="FraudGuard_Detection_History.csv",
                            mime="text/csv",
                        )

        except Exception as error:
            st.error(
                f"Unable to load detection history: {error}"
            )

    # =================================================
    # 12. TRANSACTION MANAGEMENT
    # =================================================

    elif page == "Transactions":

        st.title("Transaction Management")
        st.caption(
            "Explore and filter transaction records."
        )

        try:
            if st.session_state.results is not None:
                df = st.session_state.results.copy()
            else:
                df = load_dataset().copy()

            search = st.text_input("Search Transaction Index")

            if "Prediction" in df.columns:
                status = st.selectbox(
                    "Filter Transactions",
                    ["All", "Normal", "Suspicious"],
                )

                if status == "Normal":
                    df = df[df["Prediction"] == 0]
                elif status == "Suspicious":
                    df = df[df["Prediction"] == 1]

            if search:
                try:
                    index_value = int(search)
                    df = df.loc[df.index == index_value]
                except ValueError:
                    st.warning(
                        "Enter a valid transaction index."
                    )
                    df = df.iloc[0:0]

            st.write(
                f"Displaying {len(df):,} transactions."
            )

            st.dataframe(
                df.head(500),
                use_container_width=True,
            )

            st.download_button(
                "Download Transaction Data",
                data=df.to_csv(index=True),
                file_name="fraudguard_transactions.csv",
                mime="text/csv",
            )

        except Exception as error:
            st.error(f"Transaction error: {error}")

    # =================================================
    # 13. USER PROFILE
    # =================================================

    elif page == "Profile":

        st.title("My Profile")
        st.caption(
            "Your FraudGuard AI account information"
        )
        st.divider()

        st.subheader(f"Welcome, {user['fullname']}")

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("### Personal Information")
            st.write("**Full Name:**", user["fullname"])
            st.write("**Email Address:**", user["email"])
            st.write(
                "**Phone Number:**",
                user["phone"] or "Not provided",
            )

        with c2:
            st.markdown("### Account Information")
            st.write("**Account ID:**", user["id"])
            st.write("**Account Status:** Active")
            st.write("**Platform:** FraudGuard AI")

        st.divider()
        st.success(
            "Your account is active and authenticated."
        )


# =====================================================
# 14. APPLICATION ROUTING
# =====================================================

if st.session_state.user is None:
    authentication_page()
else:
    dashboard()
