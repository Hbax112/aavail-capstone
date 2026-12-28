import os
from flask import Flask, jsonify, request

from logger import LOG_DIR
from model import DATA_DIR, model_load, model_predict, model_train

app = Flask(__name__)
app.config["TEST_MODE"] = False

# Cache separat pentru producție (False) și teste (True)
_CACHE = {False: (None, None), True: (None, None)}


def _get_state(is_test):
    all_data, all_models = _CACHE[is_test]
    if all_models is None:
        all_data, all_models = model_load(data_dir=DATA_DIR, test=is_test)
        _CACHE[is_test] = (all_data, all_models)
    return all_data, all_models


@app.route("/", methods=["GET"])
def home():
    is_test = bool(app.config.get("TEST_MODE", False))
    _, all_models = _get_state(is_test)
    return jsonify(
        {
            "service": "AAVAIL 30-Day Revenue Forecasting API",
            "endpoints": ["/predict (POST)", "/train (POST)", "/logs (GET)", "/logs/<filename> (GET)"],
            "available_countries": sorted(all_models.keys()) if all_models else [],
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Body-ul trebuie să fie un obiect JSON valid."}), 400

    query = payload.get("query", payload)
    if not isinstance(query, dict):
        return jsonify({"error": "Câmpul 'query' trebuie să fie un obiect JSON."}), 400

    required = ["country", "year", "month", "day"]
    missing = [field for field in required if field not in query or str(query[field]).strip() == ""]
    if missing:
        return jsonify({"error": f"Lipsesc câmpuri obligatorii: {missing}"}), 400

    is_test = bool(app.config.get("TEST_MODE", False))
    all_data, all_models = _get_state(is_test)
    if not all_models:
        return jsonify({"error": "Nu există modele antrenate. Apelează mai întâi POST /train."}), 503

    try:
        result = model_predict(
            country=query["country"],
            year=query["year"],
            month=query["month"],
            day=query["day"],
            all_models=all_models,
            all_data=all_data,
            test=is_test,
        )
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/train", methods=["POST"])
def train():
    is_test = bool(app.config.get("TEST_MODE", False))
    try:
        summary = model_train(data_dir=DATA_DIR, test=is_test)
        _CACHE[is_test] = model_load(data_dir=DATA_DIR, test=is_test)
        return jsonify({"status": "trained", "test_mode": is_test, "trained_countries": summary}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/logs", methods=["GET"])
def list_logs():
    os.makedirs(LOG_DIR, exist_ok=True)
    log_files = sorted(f for f in os.listdir(LOG_DIR) if f.endswith(".log"))
    return jsonify({"log_files": log_files}), 200


@app.route("/logs/<filename>", methods=["GET"])
def get_log(filename):
    safe_name = os.path.basename(filename)
    if not safe_name.endswith(".log"):
        return jsonify({"error": "Doar fișierele .log pot fi accesate."}), 400

    path = os.path.join(LOG_DIR, safe_name)
    if not os.path.exists(path):
        return jsonify({"error": f"Logul nu există: {safe_name}"}), 404

    with open(path, "r", encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh.readlines()]
    return jsonify({"filename": safe_name, "lines": lines}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
