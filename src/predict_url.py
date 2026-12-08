"""Load the trained URL classifier and predict from a URL string."""

import argparse
import json
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd

from url_features import extract_url_features


def predict_url(url, model_directory=None, webpage_features=None):
    folder = Path(model_directory) if model_directory else Path(__file__).resolve().parent
    info = json.loads((folder / "model_info.json").read_text(encoding="utf-8"))
    if info["feature_group"] == "URL only" or webpage_features is not None:
        group = info["feature_group"]
        model_family = info["model_family"]
        model_file = "phishing_model.joblib"
        columns = info["input_features"]
    else:
        group = "URL only"
        model_family = info["url_only_model"]["model_family"]
        model_file = info["url_only_model"]["file"]
        columns = info["url_only_model"]["input_features"]

    features = extract_url_features(url) if group in {"URL only", "Combined"} else {}
    if group in {"Webpage only", "Combined"}:
        if not isinstance(webpage_features, dict):
            raise ValueError("Webpage features must be supplied as a dictionary")
        missing = [name for name in info["webpage_features"] if name not in webpage_features]
        if missing:
            raise ValueError(f"Missing required webpage features: {missing}")
        for name in info["webpage_features"]:
            value = webpage_features[name]
            try:
                numeric = float(value) if value is not None else float("nan")
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric webpage feature: {name}") from error
            features[name] = numeric if isfinite(numeric) else float("nan")

    model = joblib.load(folder / model_file)
    row = pd.DataFrame([features], columns=columns, dtype="float32")
    label = int(model.predict(row)[0])
    result = {"label": label, "prediction": info["label_names"][str(label)],
              "feature_group": group, "model_family": model_family}
    if hasattr(model, "predict_proba"):
        result["phishing_probability"] = float(model.predict_proba(row)[0, list(model.classes_).index(1)])
    else:
        result["decision_score"] = float(model.decision_function(row)[0])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a URL using the trained PhiUSIIL model")
    parser.add_argument("url", help="HTTP/HTTPS URL or hostname")
    parser.add_argument("--webpage-features", type=Path, help="JSON object of pre-extracted numeric webpage fields")
    arguments = parser.parse_args()
    try:
        values = json.loads(arguments.webpage_features.read_text(encoding="utf-8")) if arguments.webpage_features else None
        result = predict_url(arguments.url, webpage_features=values)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))
