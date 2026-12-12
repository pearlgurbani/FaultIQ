
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
import shap
import networkx as nx
import plotly.graph_objects as go

from pathlib import Path
from collections import Counter
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from ml_engine.model_loader import load_model
from ml_engine.preprocessing import prepare_features as prepare_features_reusable
from ml_engine.predictor import predict_anomalies
from graph_engine.event_graph import build_event_graph
from ml_engine.model_loader import load_model as load_faultiq_model

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FaultIQ | AI Incident Intelligence",
    page_icon="⚡",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "Datasets" / "HDFS"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "faultiq_rf_v4.pkl"
FEATURE_PATH = MODEL_DIR / "feature_columns.json"

# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return load_faultiq_model()

if not MODEL_PATH.exists() or not FEATURE_PATH.exists():
    st.error("FaultIQ model files are missing.")
    st.stop()

model, feature_columns = load_model()

# ==========================================
# 3. LOAD DATA
# ==========================================

@st.cache_data
def load_demo_data():

    events = pd.read_csv(
        DATA_DIR / "Event_occurrence_matrix.csv"
    )

    traces = pd.read_csv(
        DATA_DIR / "Event_traces.csv",
        usecols=["BlockId", "Latency", "Features"]
    )

    labels = pd.read_csv(
        DATA_DIR / "anomaly_label.csv"
    )

    data = events.drop(
        columns=["Label", "Type"],
        errors="ignore"
    ).merge(
        traces,
        on="BlockId",
        how="inner",
        validate="one_to_one"
    ).merge(
        labels[["BlockId", "Label"]],
        on="BlockId",
        how="inner",
        validate="one_to_one"
    )

    return data

# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================


def prepare_features(data):

    df = prepare_features_reusable(data)

    X = df[feature_columns].copy()

    if X.isna().any().any():
        raise ValueError(
            "Missing values found in model features."
        )

    return X


# ==========================================
# 5. LOAD ANALYSIS REPORTS
# ==========================================

def load_report(filename):

    path = REPORT_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()

root_causes = load_report(
    "root_cause_candidates.csv"
)

transitions = load_report(
    "event_transition_analysis.csv"
)

# ==========================================
# 6. HEADER
# ==========================================

st.title("⚡ FaultIQ")
st.caption(
    "AI-Powered Incident Detection & Root Cause Analysis Platform"
)

st.divider()

# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("FaultIQ Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Overview",
        "Anomaly Detection",
        "Explainability",
        "Event Graph",
        "Root Cause Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.success("Random Forest V4 loaded")
st.sidebar.write(
    f"Model features: {len(feature_columns)}"
)

# ==========================================
# 8. DATA INPUT
# ==========================================

st.sidebar.subheader("Dataset")

source = st.sidebar.radio(
    "Choose data source",
    ["HDFS Demo Dataset", "Upload CSV"]
)

try:

    if source == "HDFS Demo Dataset":

        data = load_demo_data()

        st.sidebar.caption(
            "Using original HDFS benchmark data."
        )

    else:

        uploaded = st.sidebar.file_uploader(
            "Upload CSV",
            type=["csv"]
        )

        if uploaded is None:
            st.info(
                "Upload a CSV containing E1–E29 and Latency."
            )
            st.stop()

        data = pd.read_csv(uploaded)

    if len(data) > 50000:

        st.sidebar.warning(
            "Large dataset: using a reproducible 50,000-row preview."
        )

        data = data.sample(
            n=50000,
            random_state=42
        )

   


    X = prepare_features(data)

    prediction_results = predict_anomalies(data)

    predictions = prediction_results["Prediction"].to_numpy()

    anomaly_probabilities = prediction_results[
        "Anomaly_Probability"
    ].to_numpy()

    results = data.copy()

    results["Predicted_Label"] = prediction_results[
        "Prediction_Label"
    ].to_numpy()

    results["Anomaly_Risk"] = anomaly_probabilities

    st.sidebar.success(
        f"{len(results):,} records processed"
    )

except Exception as error:

    st.error(f"Data processing error: {error}")
    st.stop()


# ==========================================
# 9. OVERVIEW
# ==========================================

if page == "Overview":

    st.subheader("System Overview")

    total = len(results)

    anomalies = int((predictions == 1).sum())

    normal = total - anomalies

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total:,}")

    col2.metric("Anomalies", f"{anomalies:,}")

    col3.metric("Normal Records", f"{normal:,}")

    col4.metric(
        "Anomaly Rate",
        f"{anomalies / max(total, 1) * 100:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Prediction Distribution")

        st.bar_chart(
            results["Predicted_Label"].value_counts()
        )

    with right:

        st.subheader("Anomaly Risk Distribution")

        st.histogram if False else None

        st.bar_chart(
            results["Anomaly_Risk"].round(1).value_counts()
            .sort_index()
        )

    st.subheader("Recent Predictions")

    st.dataframe(
        results[
            ["BlockId", "Predicted_Label", "Anomaly_Risk"]
        ].head(20),
        use_container_width=True
    )

# ==========================================
# 10. ANOMALY DETECTION
# ==========================================

elif page == "Anomaly Detection":

    st.subheader("HDFS Anomaly Detection")

    threshold = st.slider(
        "Anomaly probability threshold",
        0.0, 1.0, 0.5, 0.05
    )

    results["Risk_Decision"] = np.where(
        results["Anomaly_Risk"] >= threshold,
        "Anomaly",
        "Normal"
    )

    st.metric(
        "Detected Anomalies",
        f"{(results['Risk_Decision'] == 'Anomaly').sum():,}"
    )

    st.dataframe(
        results[
            ["BlockId", "Risk_Decision", "Anomaly_Risk"]
        ].sort_values(
            "Anomaly_Risk",
            ascending=False
        ),
        use_container_width=True
    )

    st.download_button(
        "Download predictions",
        results.to_csv(index=False),
        "faultiq_predictions.csv",
        "text/csv"
    )

# ==========================================
# 11. EXPLAINABILITY
# ==========================================

elif page == "Explainability":

    st.subheader("SHAP Explainability Engine")

    selected = st.selectbox(
        "Select a record",
        range(min(len(X), 1000))
    )

    row = X.iloc[[selected]]

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(row)

    class_index = list(model.classes_).index(1)

    if isinstance(shap_values, list):

        values = shap_values[class_index][0]

    else:

        arr = np.asarray(shap_values)

        if arr.ndim == 3:
            values = arr[0, :, class_index]
        else:
            values = arr[0]

    explanation = pd.DataFrame({
        "Feature": feature_columns,
        "Value": row.iloc[0].values,
        "SHAP_Impact": values
    })

    explanation["Direction"] = np.where(
        explanation["SHAP_Impact"] > 0,
        "Towards Anomaly",
        "Towards Normal"
    )

    explanation["Magnitude"] = (
        explanation["SHAP_Impact"].abs()
    )

    explanation = explanation.sort_values(
        "Magnitude",
        ascending=False
    )

    st.metric(
        "Predicted class",
        results.iloc[selected]["Predicted_Label"]
    )

    st.metric(
        "Anomaly probability",
        f"{results.iloc[selected]['Anomaly_Risk']:.2%}"
    )

    st.subheader("Top contributing features")

    st.dataframe(
        explanation.head(15),
        use_container_width=True
    )

    st.bar_chart(
        explanation.head(15).set_index("Feature")[
            "SHAP_Impact"
        ]
    )

# ==========================================
# 12. EVENT GRAPH
# ==========================================

elif page == "Event Graph":

    st.subheader("Event Dependency Graph")

    if "Features" not in data.columns:

        st.warning(
            "Original event sequences are unavailable "
            "for this uploaded dataset. Use HDFS Demo Dataset."
        )

    else:

        graph_index = st.selectbox(
            "Select record",
            range(min(len(data), 1000))
        )

        graph = build_event_graph(
    data.iloc[graph_index]["Features"]
)

        positions = nx.spring_layout(
            graph,
            seed=42
        )

        edge_x, edge_y = [], []

        for u, v in graph.edges():

            x0, y0 = positions[u]
            x1, y1 = positions[v]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        node_x = [positions[n][0] for n in graph.nodes()]
        node_y = [positions[n][1] for n in graph.nodes()]

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.5, color="#64748b"),
            hoverinfo="none"
        ))

        fig.add_trace(go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(graph.nodes()),
            textposition="top center",
            marker=dict(
                size=25,
                color="#2563eb"
            )
        ))

        fig.update_layout(
            title="HDFS Event Relationships",
            showlegend=False,
            template="plotly_dark",
            height=650
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================
# 13. ROOT CAUSE ANALYSIS
# ==========================================

elif page == "Root Cause Analysis":

    st.subheader("Root Cause Candidate Analysis")

    if root_causes.empty:

        st.warning(
            "Root cause report not found. "
            "Save root_cause_candidates.csv in reports/."
        )

    else:

        st.write(
            "Failure-associated event transitions "
            "ranked using block-level statistical analysis."
        )

        st.dataframe(
            root_causes.head(20),
            use_container_width=True
        )

    st.divider()

    if not transitions.empty:

        st.subheader("Event Transition Analysis")

        st.dataframe(
            transitions.head(20),
            use_container_width=True
        )

# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "FaultIQ | AI-Powered Incident Detection "
    "& Root Cause Analysis | HDFS Benchmark"
)

