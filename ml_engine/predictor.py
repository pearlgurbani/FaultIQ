
import pandas as pd
from ml_engine.preprocessing import prepare_features
from ml_engine.model_loader import load_model


def predict_anomalies(df):

    model, feature_columns = load_model()

    processed_data = prepare_features(df)

    X = processed_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = processed_data.copy()

    results["Prediction"] = predictions
    results["Anomaly_Probability"] = probabilities

    results["Prediction_Label"] = results["Prediction"].map({
        0: "Normal",
        1: "Anomaly"
    })

    return results

