import os
import unittest
import pandas as pd

from logger import LOG_DIR, update_predict_log, update_train_log


class LoggerTests(unittest.TestCase):
    def setUp(self):
        self.train_log = os.path.join(LOG_DIR, "train-test.log")
        self.predict_log = os.path.join(LOG_DIR, "predict-test.log")
        for path in (self.train_log, self.predict_log):
            if os.path.exists(path):
                os.remove(path)

    def tearDown(self):
        for path in (self.train_log, self.predict_log):
            if os.path.exists(path):
                os.remove(path)

    def test_01_train_log_create_and_fill(self):
        update_train_log("all", "2018-01-01:2019-01-01", {"rmse": 100.0}, "0.1234", 1.0, "unit test", test=True)
        self.assertTrue(os.path.exists(self.train_log))
        df = pd.read_csv(self.train_log)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "country"], "all")

    def test_02_predict_log_create_and_fill(self):
        update_predict_log("united_kingdom", [1234.5], {"ci_lower": 1000.0}, "2019-06-01", "0.0123", 1.0, test=True)
        self.assertTrue(os.path.exists(self.predict_log))
        df = pd.read_csv(self.predict_log)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "country"], "united_kingdom")
        self.assertEqual(df.loc[0, "target_date"], "2019-06-01")
