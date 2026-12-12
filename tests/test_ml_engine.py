
import unittest
import pandas as pd

from ml_engine.model_loader import load_model
from ml_engine.preprocessing import prepare_features
from ml_engine.predictor import predict_anomalies


class TestFaultIQMLEngine(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            **{
                f"E{i}": [1, 0, 3]
                for i in range(1, 30)
            },
            "Latency": [100, 200, 300],
            "BlockId": ["B1", "B2", "B3"]
        })

    def test_model_loading(self):
        model, columns = load_model()

        self.assertIsNotNone(model)
        self.assertEqual(len(columns), 35)

    def test_feature_preprocessing(self):
        features = prepare_features(self.data)

        model, columns = load_model()

        self.assertEqual(features[columns].shape, (3, 35))
        self.assertFalse(features[columns].isna().any().any())

    def test_anomaly_predictions(self):
        results = predict_anomalies(self.data)

        self.assertEqual(len(results), 3)

        self.assertIn("Prediction", results.columns)
        self.assertIn("Anomaly_Probability", results.columns)
        self.assertIn("Prediction_Label", results.columns)

        self.assertTrue(
            results["Prediction"].isin([0, 1]).all()
        )

        self.assertTrue(
            results["Anomaly_Probability"].between(0, 1).all()
        )


if __name__ == "__main__":
    unittest.main()
