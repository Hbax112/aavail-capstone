import glob
import os
import unittest

import app as api_module
from logger import LOG_DIR
from model import MODEL_DIR, model_load, model_train


def _cleanup_test_artifacts():
    for path in glob.glob(os.path.join(MODEL_DIR, "test-*.joblib")):
        os.remove(path)
    for name in ("train-test.log", "predict-test.log"):
        path = os.path.join(LOG_DIR, name)
        if os.path.exists(path):
            os.remove(path)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _cleanup_test_artifacts()
        api_module.app.config["TEST_MODE"] = True
        api_module._CACHE[True] = (None, None)
        model_train(test=True)
        all_data, all_models = model_load(test=True)
        api_module._CACHE[True] = (all_data, all_models)

        non_all = [k for k in all_models.keys() if k != "all"]
        cls.sample_country = "united_kingdom" if "united_kingdom" in all_models else non_all[0]
        sample_date = all_data["all"]["date"].iloc[-35]
        cls.year, cls.month, cls.day = str(sample_date.year), f"{sample_date.month:02d}", f"{sample_date.day:02d}"
        cls.client = api_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        api_module.app.config["TEST_MODE"] = False
        api_module._CACHE[True] = (None, None)
        _cleanup_test_artifacts()

    def test_01_home(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("available_countries", resp.get_json())

    def test_02_predict_all(self):
        resp = self.client.post(
            "/predict",
            json={"query": {"country": "all", "year": self.year, "month": self.month, "day": self.day}},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["country"], "all")
        self.assertGreaterEqual(data["y_pred"][0], 0.0)

    def test_03_predict_single_country_flat_json(self):
        resp = self.client.post(
            "/predict",
            json={"country": self.sample_country, "year": self.year, "month": self.month, "day": self.day},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["country"], self.sample_country)

    def test_04_predict_invalid_input(self):
        resp = self.client.post("/predict", json={"country": "all", "year": "2019"})
        self.assertEqual(resp.status_code, 400)
        resp_bad_date = self.client.post(
            "/predict",
            json={"country": "all", "year": "2019", "month": "13", "day": "01"},
        )
        self.assertEqual(resp_bad_date.status_code, 400)

    def test_05_logs_endpoints(self):
        list_resp = self.client.get("/logs")
        self.assertEqual(list_resp.status_code, 200)
        self.assertIn("predict-test.log", list_resp.get_json()["log_files"])

        read_resp = self.client.get("/logs/predict-test.log")
        self.assertEqual(read_resp.status_code, 200)
        self.assertGreaterEqual(len(read_resp.get_json()["lines"]), 2)

    def test_06_train_endpoint(self):
        resp = self.client.post("/train")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["test_mode"])
