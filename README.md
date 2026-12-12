# ⚡ FaultIQ — AI-Powered Incident Detection & Root Cause Analysis

FaultIQ is a machine learning-based incident intelligence platform designed to detect anomalies in HDFS logs, explain model predictions, visualize event relationships, and identify statistical patterns associated with system failures.

The platform combines Random Forest classification, SHAP explainability, event transition graphs, and statistical analysis in an interactive Streamlit dashboard.

## 🚀 Key Features

- **Anomaly Detection:** Identifies potentially anomalous HDFS blocks using a trained Random Forest classifier.
- **Risk Scoring:** Provides anomaly probabilities for individual records.
- **Explainable AI:** Uses SHAP to identify features influencing model predictions.
- **Event Graph Visualization:** Builds directed graphs representing event sequences and relationships.
- **Root Cause Candidate Analysis:** Uses event transition frequencies and Fisher's exact test to identify transitions associated with failed blocks.
- **Interactive Dashboard:** Provides five modules through a Streamlit interface.
- **CSV Upload:** Supports compatible HDFS-formatted input data.

## 🧠 Machine Learning Model

FaultIQ uses a Random Forest Classifier trained on HDFS benchmark data.

### Model Features

The model uses 35 features:

- 29 event occurrence features (E1–E29)
- Latency
- Five engineered features:
  - total_events
  - active_events
  - max_event_count
  - mean_event_count
  - event_std

### Model Evaluation

The recorded Random Forest V4 evaluation results are:

| Metric | Result |
|---|---:|
| Accuracy | 99.9835% |
| Precision | 99.59% |
| Recall | 99.85% |
| F1 Score | 99.72% |
| ROC-AUC | 0.999984 |
| PR-AUC | 0.999255 |

Evaluation used a five-fold StratifiedGroupKFold approach with identical feature vectors grouped together to prevent exact duplicate feature rows from crossing the train/test split.

**Evaluation limitation:** Grouping identical feature vectors does not guarantee independence between workloads or time periods. These results should not be interpreted as proof of generalization to unseen production environments.


---


## 🖥️ Dashboard Screenshots

### 1. Overview
![FaultIQ Overview](screenshots/overview.png)

### 2. Anomaly Detection
![Anomaly Detection](screenshots/anomaly_detection.png)

### 3. Explainability — SHAP
![SHAP Explainability](screenshots/explainability.png)

### 4. Event Graph
![Event Graph](screenshots/event_graph.png)

### 5. Root Cause Analysis
![Root Cause Analysis](screenshots/root_cause_analysis.png)

## 🔍 Explainable AI

FaultIQ integrates SHAP (SHapley Additive exPlanations) to interpret model predictions.

It provides:
- Feature contribution values
- Direction of contribution towards Anomaly or Normal
- Ranked feature importance for individual records

SHAP contributions explain model behaviour; they do not establish causal relationships.

## 📊 Event Graph & Root Cause Analysis

The Graph Engine uses NetworkX to represent event sequences as directed graphs.

Root cause candidate analysis uses:
- Event transition extraction
- Failed versus successful block comparisons
- Fisher's exact test
- Benjamini–Hochberg multiple-testing correction

The resulting transitions are statistical associations, not confirmed causal root causes.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Graph Analysis | NetworkX |
| Statistical Analysis | SciPy, Statsmodels |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Development Environment | VS Code, Jupyter Notebook |

## 🏗️ Project Structure

```text
FaultIQ/
│
├── backend/
├── Datasets/
│   └── HDFS/
│
├── frontend/
│   └── app.py
│
├── graph_engine/
│   ├── __init__.py
│   ├── event_graph.py
│   └── root_cause.py
│
├── ml_engine/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model_loader.py
│   ├── predictor.py
│   └── evaluation.py
│
├── models/
│   ├── faultiq_rf_v4.pkl
│   └── feature_columns.json
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── reports/
├── tests/
│   ├── test_graph_engine.py
│   └── test_ml_engine.py
│
├── requirements.txt
├── .gitignore
