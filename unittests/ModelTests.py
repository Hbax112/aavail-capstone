import glob
import os
import unittest

from logger import LOG_DIR
from model import MODEL_DIR, model_load, model_predict, model_train


def _cleanup_test_artifacts():
    for path in glob.glob(os.path.join(MODEL_DIR, "test-*.joblib")):
        os.remove(path)
    for name in ("train-test.log", "predict-test.log"):
        path = os.path.join(LOG_DIR, name)
        if os.path.exists(path):
            os.remove(path)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _cleanup_test_artifacts()
        cls.summary = model_train(test=True)
        cls.all_data, cls.all_models = model_load(test=True)
        non_all = [k for k in cls.all_models.keys() if k != "all"]
        cls.sample_country = "united_kingdom" if "united_kingdom" in cls.all_models else non_all[0]
        sample_date = cls.all_data["all"]["date"].iloc[-35]
        cls.year, cls.month, cls.day = sample_date.year, sample_date.month, sample_date.day

    @classmethod
    def tearDownClass(cls):
        _cleanup_test_artifacts()

    def test_01_train_creates_isolated_test_models(self):
        self.assertIn("all", self.summary)
        test_files = glob.glob(os.path.join(MODEL_DIR, "test-*.joblib"))
        self.assertGreaterEqual(len(test_files), 2)

    def test_02_load_returns_models_and_data(self):
        self.assertIn("all", self.all_models)
        self.assertIn(self.sample_country, self.all_models)
        self.assertGreater(len(self.all_data["all"]), 0)

    def test_03_predict_all_and_single_country(self):
        for target in ("all", self.sample_country):
            res = model_predict(target, self.year, self.month, self.day, self.all_models, self.all_data, test=True)
            self.assertIsInstance(res["y_pred"], list)
            self.assertGreaterEqual(res["y_pred"][0], 0.0)
            self.assertLessEqual(res["y_proba"]["ci_lower"], res["y_pred"][0])
            self.assertGreaterEqual(res["y_proba"]["ci_upper"], res["y_pred"][0])

    def test_04_predict_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            model_predict("all", 2019, 13, 1, self.all_models, self.all_data, test=True)
        with self.assertRaises(ValueError):
            model_predict("mars_colony", self.year, self.month, self.day, self.all_models, self.all_data, test=True)
