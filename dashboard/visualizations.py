
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc
)
CHART_TEMPLATE = "plotly_dark"
def fraud_distribution_chart(df):
    counts = df["Class"].value_counts().reindex(
        [0, 1],
        fill_value=0
    )
    chart_data = pd.DataFrame({
        "Transaction": [
            "Legitimate",
            "Fraud"
        ],
        "Count": counts.values
    })
    fig = px.pie(
        chart_data,
        names="Transaction",
        values="Count",
        hole=0.5,
        color="Transaction",
        color_discrete_map={
            "Legitimate": "#00CC96",
            "Fraud": "#EF553B"
        }
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        title="Fraud Distribution"
    )
    return fig
def amount_distribution_chart(df):
    fig = px.histogram(
        df,
        x="Amount",
        color="Class",
        nbins=50,
        opacity=0.8,
        color_discrete_map={
            0: "#00CC96",
            1: "#EF553B"
        },
        title="Transaction Amount Distribution"
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        xaxis_title="Transaction Amount",
        yaxis_title="Number of Transactions"
    )
    return fig
def confusion_matrix_chart(y_true, y_pred):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count"
        },
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        title="Confusion Matrix"
    )

    fig.update_layout(
        template=CHART_TEMPLATE
    )
    return fig
def roc_curve_chart(y_true, probabilities):
    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities
    )
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC AUC = {roc_auc:.4f}",
            line=dict(
                color="#00CC96",
                width=3
            )
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(
                dash="dash",
                color="gray"
            )
        )
    )
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=CHART_TEMPLATE
    )
    return fig
def precision_recall_chart(
    y_true,
    probabilities
):
    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )
    pr_auc = auc(recall, precision)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PR AUC = {pr_auc:.4f}",
            line=dict(
                color="#FFA15A",
                width=3
            )
        )
    )
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=CHART_TEMPLATE
    )
    return fig
def correlation_chart(df):
    correlation = df.corr(
        numeric_only=True
    )
    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap"
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=750
    )
    return fig
