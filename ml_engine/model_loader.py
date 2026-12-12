
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

def load_model():

    model_path = MODEL_DIR / "faultiq_rf_v4.pkl"
    columns_path = MODEL_DIR / "feature_columns.json"

    model = joblib.load(model_path)

    with open(columns_path, "r") as file:
        feature_columns = json.load(file)

    return model, feature_columns
