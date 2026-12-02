
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = (ROOT_DIR / "data" / "processed"/ "creditcard_test.csv")
MODEL_DIR = ROOT_DIR / "models"
st.set_page_config(page_title="Credit Card Fraud Explorer",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
/* Main background */
.stApp {
    background-color: #F3F7FC;
    color: #1E3553;
}
/* Main container */
.main .block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}
/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #E3EDFA;
    border-right: 1px solid #D0DFF0;
}
/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #183B63;
}
/* Sidebar title */
[data-testid="stSidebar"] h1 {
    font-size: 30px !important;
}
/* Sidebar navigation heading */
[data-testid="stSidebar"] label {
    font-size: 18px !important;
}
/* Sidebar navigation options */
[data-testid="stSidebar"] [role="radiogroup"] p {
    font-size: 18px !important;
}
/* Sidebar captions */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    font-size: 15px !important;
}
/* Sidebar information text */
[data-testid="stSidebar"] [data-testid="stAlert"] p {
    font-size: 16px !important;
}
/* Headings */
h1, h2, h3 {
    color: #173F70 !important;
    font-weight: 700;
}
/* Paragraphs */
p, label {
    color: #526B89;
}
/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE7F5;
    box-shadow: 0 3px 12px rgba(30, 70, 120, 0.05);
}
/* Metric values */
[data-testid="stMetricValue"] {
    color: #1677E8;
    font-weight: 700;
}
/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #1677E8 !important;
    color: #FFFFFF !important;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 9px 18px;
}

/* Button text */
.stButton > button p,
.stDownloadButton > button p {
    color: #FFFFFF !important;
}

/* Button hover */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #095CB8 !important;
    color: #FFFFFF !important;
}
/* Input fields */
.stNumberInput input {
    border-radius: 7px;
}
/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #DCE7F5;
    border-radius: 10px;
}
/* Alerts */
[data-testid="stAlert"] {
    border-radius: 9px;
}
/* Dividers */
hr {
    border-color: #D5E2F2;
}
/* Expanders */
[data-testid="stExpander"] {
    background-color: white;
    border-radius: 10px;
    border: 1px solid #DCE7F5;
}
</style>
""", unsafe_allow_html=True)
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(
            MODEL_DIR / "logistic_regression.pkl"
        ),
        "KNN": joblib.load(
            MODEL_DIR / "knn.pkl"
        )
    }
@st.cache_data(show_spinner=False)
def get_model_probabilities(model_name, X_test):
    model = models[model_name]
    batch_size = 2000
    probabilities = []
    for start in range(0, len(X_test), batch_size):
        end = start + batch_size
        batch = X_test.iloc[start:end]
        batch_probabilities = model.predict_proba(batch)[:, 1]
        probabilities.extend(batch_probabilities)
    return probabilities
try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()
if "Class" not in df.columns:
    st.error("Dataset must contain a Class column.")
    st.stop()
if df.empty:
    st.error("Dataset is empty.")
    st.stop()
required_columns = ["Time", "Amount", "Class"]
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]
if missing_columns:
    st.error(
        f"Dataset is missing required columns: {missing_columns}"
    )
    st.stop()
if df["Class"].isna().any():
    st.error("Target column contains missing values.")
    st.stop()
if not df["Class"].isin([0, 1]).all():
    st.error("Class column must contain only 0 and 1.")
    st.stop()
X_test = df.drop(columns=["Class"])
y_test = df["Class"].astype(int)
non_numeric = X_test.select_dtypes(
    exclude="number"
).columns.tolist()
if non_numeric:
    st.error(f"Non-numeric features found: {non_numeric}")
    st.stop()
if X_test.isna().any().any():
    st.error("Feature columns contain missing values.")
    st.stop()
try:
    models = load_models()
except Exception as e:
    st.error(f"Unable to load models: {e}")
    st.stop()
for name, model in models.items():
    if hasattr(model, "feature_names_in_"):
        if list(model.feature_names_in_) != list(X_test.columns):
            st.error(
                f"Feature mismatch in {name}."
            )
            st.stop()
    elif hasattr(model, "n_features_in_"):
        if model.n_features_in_ != X_test.shape[1]:
            st.error(
                f"Feature count mismatch in {name}."
            )
            st.stop()
st.sidebar.title("Fraud Explorer")
st.sidebar.caption(
    "Credit Card Fraud anomaly and risk detection System"
)
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Fraud Predictor",
        "Fraud Analytics",
        "Transaction Explorer"
    ]
)
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Project Information**
    \n Data Science Based Credit Card Fraud Detection
    Models:
    - Logistic Regression
    - K-Nearest Neighbors
    """
)
st.sidebar.caption(
    "Data Science Project"
)
if page == "Overview":
    st.title("Credit Card Fraud Explorer")
    total = len(df)
    fraud = int((df["Class"] == 1).sum())
    genuine = int((df["Class"] == 0).sum())
    fraud_percentage = fraud / total * 100 if total else 0
    fraud_amount = df.loc[
        df["Class"] == 1, "Amount"
    ].sum()
    st.subheader("Transaction Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Transactions", f"{fraud:,}")
    c3.metric("genuine", f"{genuine:,}")
    c4.metric("Fraud Rate", f"{fraud_percentage:.3f}%")
    c5.metric("Fraud Amount (Euro)", f"{fraud_amount:,}")
    st.markdown("---")
    st.subheader("Transaction Analysis")
    left, right = st.columns(2)
    distribution = pd.DataFrame({
        "Transaction Type": ["genuine", "Fraud"],
        "Count": [genuine, fraud]
    })
    with left:
        fig = px.pie(
            distribution,
            names="Transaction Type",
            values="Count",
            hole=0.55,
            color="Transaction Type",
            color_discrete_map={
                "genuine": "#1677E8",
                "Fraud": "#FF4B64"
            },
            title="Fraud vs genuine Distribution"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    with right:
        fig = px.bar(
            distribution,
            x="Transaction Type",
            y="Count",
            color="Transaction Type",
            text_auto=True,
            color_discrete_map={
                "genuine": "#1677E8",
                "Fraud": "#FF4B64"
            },
            title="Transaction Count Comparison"
        )
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    st.markdown("---")
    st.subheader("Fraud Amount Analysis")
    if fraud > 0:
        fig = px.histogram(
            df[df["Class"] == 1],
            x="Amount",
            nbins=30,
            color_discrete_sequence=["#FF4B64"],
            title="Distribution of Fraud Transaction Amounts")
        st.plotly_chart(
            fig,
            use_container_width=True
        )
    else:
        st.info("No fraud records available.")
    st.markdown("---")
    st.subheader("Dataset Information")
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset Records", f"{total:,}")
    c2.metric("Total Features", X_test.shape[1])
    c3.metric("Fraud Imbalance Ratio",f"{genuine / fraud:.1f}:1" if fraud else "N/A")
    with st.expander("View Dataset Columns"):
        st.write(list(df.columns))
elif page == "Fraud Predictor":
    st.title("Credit Card Fraud Predictor")
    st.markdown("---")
    model_name = st.selectbox(
        "Select Prediction Model",
        list(models.keys()),
        key="user_model"
    )
    model = models[model_name]
    st.subheader("Transaction Information")
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input(
            "Transaction Amount (Euro)",
            min_value=0.0,
            value=100.0,
            step=10.0,
            format="%.2f"
        )
    with col2:
        transaction = st.number_input(
            "Elapsed Time Since First Transaction (seconds)",
            min_value=0.0,
            value=3600.0,
            step=1800.0
        )
    transaction_time = transaction * 3600
    st.markdown("---")
    st.subheader("Additional Transaction Features")
    st.info(
        "The original models require V1 to V28. "
        "These anonymized features must also be provided "
        "for a valid prediction."
    )
    inputs = {}
    sample_index = st.selectbox(
        "Select a reference feature profile",
        range(len(X_test)),
        format_func=lambda i: f"Feature Profile {i + 1}"
    )
    sample = X_test.iloc[sample_index]
    inputs["Time"] = transaction_time
    inputs["Amount"] = amount
    feature_columns = [
        col for col in X_test.columns
        if col not in ["Time", "Amount"]
    ]
    with st.expander("View and Modify V1–V28 Features"):
        for feature in feature_columns:
            inputs[feature] = st.number_input(
                feature,
                value=float(sample[feature]),
                format="%.6f",
                key=f"user_{feature}"
            )
    st.markdown("---")
    threshold = st.slider(
        "Fraud Classification Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05
    )
    if st.button(
        "Predict Fraud",
        use_container_width=True
    ):
        try:
            input_df = pd.DataFrame(
                [inputs],
                columns=X_test.columns
            )
            probability = model.predict_proba(
                input_df
            )[0][1]
            prediction = int(
                probability >= threshold
            )
            st.markdown("---")
            st.subheader("Prediction Results")
            c1, c2 = st.columns(2)
            c1.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )
            c2.metric(
                "Predicted Result",
                "FRAUD" if prediction == 1
                else "genuine"
            )
            st.write("Fraud Probability")
            st.progress(float(probability))
            if prediction == 1:
                st.error(
                    "Potential Fraud Detected!"
                )
            else:
                st.success(
                    "Transaction classified as genuine."
                )
        except Exception as e:
            st.error(
                f"Prediction failed: {e}"
            )
elif page == "Fraud Analytics":
    st.title("Fraud and Risk Analytics Explorer")
    analysis_source = st.radio(
        "Select Analytics Data Source",
        [
            "Existing Test Dataset",
            "User-Entered Transaction"
        ],
        horizontal=True
    )
    if analysis_source == "User-Entered Transaction":
        st.markdown("---")
        st.subheader("User Transaction Risk Analysis")
        st.info(
        "Enter transaction details. The application will "
        "automatically use anonymized features from your "
        "existing test dataset."
        )
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input(
            "Transaction Amount (Euro)",
            min_value=0.0,
            value=100.0,
            step=10.0,
            format="%.2f"
            )
        with col2:
            transaction = st.number_input(
            "Transaction Time (Seconds)",
            min_value=0.0,
            value=3600.0,
            step=1800.0
            )
        transaction_time = transaction * 3600
        st.markdown("---")
        st.subheader("Transaction Feature Profile")
        st.info(
        "V1–V28 values will be automatically obtained "
        "from an existing dataset transaction."
        )
        sample_index = st.selectbox(
        "Select Dataset Feature Profile",
        range(len(X_test)),
        format_func=lambda i: f"Dataset Transaction {i + 1}",
        key="user_analytics_sample"
        )
        sample = X_test.iloc[sample_index]
        feature_columns = [
        col for col in X_test.columns
        if col not in ["Time", "Amount"]
        ]
        inputs = {}
        inputs["Time"] = transaction_time
        inputs["Amount"] = amount
        for feature in feature_columns:
            inputs[feature] = float(sample[feature])
        input_df = pd.DataFrame(
            [inputs],
            columns=X_test.columns
        )
        with st.expander("View Automatically Selected Features"):
            st.dataframe(
            input_df,
            use_container_width=True,
            hide_index=True
            )
        st.caption(
        "The selected dataset transaction supplies V1–V28. "
        "Only Amount and Time are entered by the user."
        )
        st.markdown("---")
        threshold = st.slider(
        "Fraud Classification Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        key="user_analytics_threshold"
        )
        if st.button(
        "Analyze Transaction Risk",
        use_container_width=True
        ):
            try:
                results = []
                for model_name, model in models.items():
                    probability = float(
                    model.predict_proba(input_df)[0][1]
                    )
                    prediction = int(
                    probability >= threshold
                    )
                    if probability < 0.30:
                        risk = "Low Risk"
                    elif probability < 0.70:
                        risk = "Medium Risk"
                    else:
                        risk = "High Risk"
                    results.append({
                        "Model": model_name,
                        "Fraud Probability": probability * 100,
                        "Prediction": (
                        "FRAUD" if prediction == 1
                        else "genuine"
                        ),
                        "Risk Level": risk
                    })
                st.markdown("---")
                st.subheader("Transaction Analysis Results")
                for result in results:
                    st.markdown(f"### {result['Model']}")
                    c1, c2, c3 = st.columns(3)
                    c1.metric(
                    "Fraud Probability",
                    f"{result['Fraud Probability']:.2f}%"
                    )
                    c2.metric(
                    "Prediction",
                    result["Prediction"]
                    )
                    c3.metric(
                    "Risk Level",
                    result["Risk Level"]
                    )
                    st.progress(
                    result["Fraud Probability"] / 100
                    )
                st.markdown("---")
                st.subheader("Model Comparison")
                results_df = pd.DataFrame(results)
                st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
                )
                st.markdown("---")
                st.subheader("Historical Transaction Comparison")
                fraud_amounts = df.loc[
                df["Class"] == 1, "Amount"
                ]
                genuine_amounts = df.loc[
                df["Class"] == 0, "Amount"
                ]
                c1, c2 = st.columns(2)
                c1.metric(
                "Historical Fraud Median(Euro)",
                f"{fraud_amounts.median():.2f}"
                )
                c2.metric(
                "Historical genuine Median(Euro)",
                f"{genuine_amounts.median():.2f}"
                )
                fig = px.histogram(
                df,
                x="Amount",
                color="Class",
                nbins=40,
                color_discrete_map={
                    0: "#1677E8",
                    1: "#FF4B64"
                },
                title="User Transaction vs Historical Amounts"
                )
                fig.add_vline(
                x=amount,
                line_color="green",
                line_dash="dash",
                annotation_text="User Transaction"
                )
                st.plotly_chart(
                fig,
                use_container_width=True
                )
                st.caption(
                "This analysis combines user-entered Amount and Time "
                "with V1–V28 from the selected dataset profile. "
                "The result is a demonstration, not a verified "
                "prediction for a completely new transaction."
                )

            except Exception as e:

                st.error(
                f"Transaction analysis failed: {e}"
                )
    else:
        st.markdown("---")
        st.subheader("Transaction Filters")
        c1, c2 = st.columns(2)
        max_amount = float(df["Amount"].max())
        with c1:
            amount_range = st.slider(
                "Transaction Amount Range",
                min_value=0.0,
                max_value=max_amount,
                value=(0.0, max_amount),
                key="dataset_amount_range"
            )
        with c2:
            transaction_type = st.selectbox(
                "Transaction Type",
                ["All", "Fraud", "genuine"],
                key="dataset_transaction_type"
            )
        filtered = df[
            df["Amount"].between(
                amount_range[0],
                amount_range[1]
            )
        ]
        if transaction_type == "Fraud":
            filtered = filtered[
                filtered["Class"] == 1
            ]
        elif transaction_type == "genuine":
            filtered = filtered[
                filtered["Class"] == 0
            ]
        st.markdown("---")
        fraud_count = int(
            (filtered["Class"] == 1).sum()
        )
        genuine_count = int(
            (filtered["Class"] == 0).sum()
        )
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Filtered Transactions",
            f"{len(filtered):,}"
        )
        c2.metric(
            "Fraud Transactions",
            f"{fraud_count:,}"
        )
        c3.metric(
            "genuine Transactions",
            f"{genuine_count:,}"
        )
        if filtered.empty:
            st.warning(
                "No transactions match your selected filters."
            )
        else:
            st.markdown("---")
            st.subheader("Transaction Amount Distribution")
            fig = px.histogram(
                filtered,
                x="Amount",
                color="Class",
                nbins=40,
                color_discrete_map={
                    0: "#1677E8",
                    1: "#FF4B64"
                },
                labels={
                    "Class": "Transaction Type"
                }
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.markdown("---")
            st.subheader("Transaction Activity Over Time")
            sampled_data = filtered.sample(
                n=min(3000, len(filtered)),
                random_state=42
            )
            fig = px.scatter(
                sampled_data,
                x="Time",
                y="Amount",
                color="Class",
                color_discrete_map={
                    0: "#1677E8",
                    1: "#FF4B64"
                },
                labels={
                    "Class": "Transaction Type",
                    "Time": "Transaction Time",
                    "Amount": "Transaction Amount"
                }
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.markdown("---")
            st.subheader("Fraud Amount Analysis")
            fraud_data = filtered[
                filtered["Class"] == 1
            ]
            if not fraud_data.empty:
                fig = px.box(
                    fraud_data,
                    y="Amount",
                    color_discrete_sequence=["#FF4B64"],
                    title="Fraud Transaction Amount Distribution"
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
            else:
                st.info(
                    "No fraud transactions in the selected filters."
                )
            st.markdown("---")
            st.subheader("Filtered Transaction Records")
            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )
            st.markdown("---")
            st.subheader("Fraud Detection Model Insights")
            selected_model = st.selectbox(
                "Select Machine Learning Model",
                list(models.keys()),
                key="analytics_model"
            )
            threshold = st.slider(
                "Classification Threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05,
                key="analytics_threshold"
            )
            with st.spinner(
                f"Running {selected_model} predictions..."
            ):
                probabilities = get_model_probabilities(
                    selected_model,
                    X_test
                )
            probabilities = pd.Series(
                probabilities
            ).to_numpy()
            predictions = (
                probabilities >= threshold
            ).astype(int)
            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )
            tn, fp, fn, tp = cm.ravel()
            fig = px.imshow(
                cm,
                text_auto=True,
                x=[
                    "Predicted genuine",
                    "Predicted Fraud"
                ],
                y=[
                    "Actual genuine",
                    "Actual Fraud"
                ],
                color_continuous_scale="Blues",
                aspect="auto",
                title=f"{selected_model} - Confusion Matrix"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("True Negatives", f"{tn:,}")
            c2.metric("False Positives", f"{fp:,}")
            c3.metric("False Negatives", f"{fn:,}")
            c4.metric("True Positives", f"{tp:,}")
            fpr, tpr, _ = roc_curve(
                y_test,
                probabilities
            )
            roc_auc = roc_auc_score(
                y_test,
                probabilities
            )
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC AUC = {roc_auc:.4f}",
                line=dict(
                    color="#1677E8",
                    width=3
                )
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(
                    dash="dash",
                    color="gray"
                )
            ))
            fig.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                template="plotly_white"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.metric(
                "ROC-AUC Score",
                f"{roc_auc:.4f}"
            )
            precision, recall, _ = precision_recall_curve(
                y_test,
                probabilities
            )
            pr_auc = average_precision_score(
                y_test,
                probabilities
            )
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"Average Precision = {pr_auc:.4f}",
                line=dict(
                    color="#FF4B64",
                    width=3
                )
            ))
            fig.update_layout(
                title="Precision-Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision",
                template="plotly_white"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
            st.metric(
                "Average Precision Score",
                f"{pr_auc:.4f}"
            )
            st.markdown("---")
            st.subheader("Classification Performance")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Accuracy",
                f"{accuracy_score(y_test, predictions):.4f}"
            )
            c2.metric(
                "Precision",
                f"{precision_score(y_test, predictions, zero_division=0):.4f}"
            )
            c3.metric(
                "Recall",
                f"{recall_score(y_test, predictions, zero_division=0):.4f}"
            )
            c4.metric(
                "F1 Score",
                f"{f1_score(y_test, predictions, zero_division=0):.4f}"
            )
elif page == "Transaction Explorer":
        st.title("Transaction Explorer")
        search_id = st.number_input(
            "Enter Transaction Row Number",
            min_value=1,
            max_value=len(df),
            value=1,
            step=1
        )
        selected_row = df.iloc[int(search_id) - 1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Transaction Number", f"{int(search_id)}")
        c2.metric("Transaction Amount (Euro)", f"{selected_row['Amount']:.2f}")
        c3.metric("Actual Class", "FRAUD" if selected_row["Class"] == 1 else "genuine")
        with st.expander("View Complete Transaction Features"):
            st.dataframe(
                X_test.iloc[int(search_id) - 1].to_frame(
                    name="Feature Value"
            ),
            use_container_width=True
        )
        non_numeric = X_test.select_dtypes(
        exclude="number"
        ).columns.tolist()
        if non_numeric:
            st.error(f"Non-numeric features found: {non_numeric}")
            st.stop()
        if X_test.isna().any().any():
            st.error("Feature columns contain missing values.")
            st.stop()
        st.markdown("---")
        st.subheader("Machine Learning Investigation")
        selected_model = st.selectbox(
        "Choose Prediction Model",
        list(models.keys()),
        key="explorer_model"
     )
        model = models[selected_model]
        transaction_input = X_test.iloc[
        [int(search_id) - 1]
        ]
        probability = model.predict_proba(
        transaction_input
        )[0][1]
        predicted_class = int(probability >= 0.5)
        actual_class = int(selected_row["Class"])
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )
        c2.metric(
            "Predicted Class",
            "FRAUD" if predicted_class else "genuine"
        )
        c3.metric(
            "Actual Class",
            "FRAUD" if actual_class else "genuine"
        )
        st.progress(float(probability))
        if actual_class == predicted_class:
            st.success(
                "Model prediction matches the actual dataset label."
            )
        elif predicted_class == 1 and actual_class == 0:
            st.warning(
                "False Positive: genuine transaction predicted as fraud."
            )
        elif predicted_class == 0 and actual_class == 1:
            st.error(
                "False Negative: Fraud transaction predicted as genuine."
            )
        st.markdown("---")
        st.subheader("Explore Transaction Records")
        transaction_filter = st.selectbox(
            "Filter Transactions",
            ["All", "Fraud Only", "genuine Only"]
        )
        if transaction_filter == "Fraud Only":
            explorer_data = df[df["Class"] == 1]
        elif transaction_filter == "genuine Only":
            explorer_data = df[df["Class"] == 0]
        else:
            explorer_data = df
        st.write(
            f"Showing {len(explorer_data):,} transactions"
        )
        st.dataframe(
        explorer_data,
        use_container_width=True,
        hide_index=True
        )
        csv = explorer_data.to_csv(
            index=False
        ).encode("utf-8")
        st.download_button(
        "Download Investigation Records",
        data=csv,
        file_name="transaction_investigation.csv",
        mime="text/csv"
        )