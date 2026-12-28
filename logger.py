import csv
import os
import time
import uuid
from datetime import date

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

TRAIN_HEADER = [
    "unique_id",
    "timestamp",
    "country",
    "x_shape_or_period",
    "eval_test",
    "model_version",
    "model_version_note",
    "runtime",
]

PREDICT_HEADER = [
    "unique_id",
    "timestamp",
    "country",
    "y_pred",
    "y_proba",
    "target_date",
    "model_version",
    "runtime",
]


def _get_log_path(prefix, test=False, log_dir=None):
    target_dir = log_dir or LOG_DIR
    os.makedirs(target_dir, exist_ok=True)
    if test:
        return os.path.join(target_dir, f"{prefix}-test.log")
    today = date.today()
    return os.path.join(target_dir, f"{prefix}-{today.year}-{today.month}.log")


def update_train_log(country, date_range, eval_test, runtime, model_version, model_version_note, test=False, log_dir=None):
    """Adaugă o intrare în logul de antrenare."""
    logfile = _get_log_path("train", test=test, log_dir=log_dir)
    write_header = not os.path.exists(logfile)

    with open(logfile, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        if write_header:
            writer.writerow(TRAIN_HEADER)
        writer.writerow(
            [
                str(uuid.uuid4()),
                time.asctime(),
                str(country),
                str(date_range),
                str(eval_test),
                str(model_version),
                str(model_version_note),
                str(runtime),
            ]
        )
    return logfile


def update_predict_log(country, y_pred, y_proba, target_date, runtime, model_version, test=False, log_dir=None):
    """Adaugă o intrare în logul de predicții."""
    logfile = _get_log_path("predict", test=test, log_dir=log_dir)
    write_header = not os.path.exists(logfile)

    with open(logfile, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        if write_header:
            writer.writerow(PREDICT_HEADER)
        writer.writerow(
            [
                str(uuid.uuid4()),
                time.asctime(),
                str(country),
                str(y_pred),
                str(y_proba),
                str(target_date),
                str(model_version),
                str(runtime),
            ]
        )
    return logfile
