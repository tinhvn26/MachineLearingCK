"""Run the PhiUSIIL experiments locally (CPU).

The training, split, feature selection, tuning, metrics and export logic are
derived from notebooks/PhiUSIIL_Independent_Model_Kaggle.ipynb.
The CLI only adds path arguments, imports the reusable helpers, and uses
a non-interactive plotting backend.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

if __name__ != "__main__":
    raise RuntimeError("Run train.py from the command line instead of importing it.")

parser = argparse.ArgumentParser(description="Train and evaluate the four PhiUSIIL classifiers")
parser.add_argument("--csv", default=os.environ.get("PHIUSIIL_CSV"),
                    help="Path to the original PhiUSIIL CSV")
parser.add_argument("--output-dir", default=os.environ.get("PHIUSIIL_WORK", "working"),
                    help="Directory for generated results and ZIP (default: working)")
args = parser.parse_args()
if not args.csv:
    parser.error("Supply --csv or set PHIUSIIL_CSV")
dataset = Path(args.csv).expanduser().resolve()
if not dataset.is_file():
    parser.error(f"CSV not found: {dataset}")
os.environ["PHIUSIIL_CSV"] = str(dataset)
os.environ["PHIUSIIL_WORK"] = str(Path(args.output_dir).expanduser().resolve())
SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")

# ========================================================================
# Notebook cell 2
# ========================================================================
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
def display(obj):
    # Save figures via save_figure; print compact tables in a terminal.
    if isinstance(obj, pd.DataFrame):
        print(obj.to_string(index=False, max_rows=20, max_cols=20))
    elif not isinstance(obj, matplotlib.figure.Figure):
        print(obj)

SEED = 42
N_JOBS = min(4, os.cpu_count() or 1)
DATA_PATH = os.environ.get("PHIUSIIL_CSV", "")  # Hoặc điền đường dẫn CSV Kaggle ở đây.
WORK = Path(os.environ.get("PHIUSIIL_WORK", "/kaggle/working" if Path("/kaggle/working").exists() else "./working")).resolve()
OUT = WORK / "phiusiil_independent_results"
TABLE_DIR = OUT / "tables"
FIGURE_DIR = OUT / "figures"
MODEL_DIR = OUT / "model"
for folder in (TABLE_DIR, FIGURE_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

artifacts = []
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 250, "font.size": 10})


def save_table(frame, name):
    path = TABLE_DIR / f"{name}.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    artifacts.append(path)


def save_figure(fig, name):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        path = FIGURE_DIR / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight")
        artifacts.append(path)
    display(fig)
    plt.close(fig)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


print(f"Python {platform.python_version()} | scikit-learn {sklearn.__version__} | CPU jobs {N_JOBS}")
print("Output:", OUT)

# ========================================================================
# Notebook cell 4
# ========================================================================
feature_path = MODEL_DIR / "url_features.py"
shutil.copyfile(SRC / "url_features.py", feature_path)
artifacts.append(feature_path)
from url_features import FEATURE_NAMES, analyze_url, extract_url_features

assert extract_url_features("http://www.example.org/") == extract_url_features("https://example.org")
assert len(extract_url_features("https://example.org/docs?id=1")) == 26
print("URL feature extractor ready:", len(FEATURE_NAMES), "features")

# ========================================================================
# Notebook cell 6
# ========================================================================
from data_preparation import (WEBPAGE_FEATURES, prepare_dataset, row_hash,
                              build_disjoint_groups, grouped_split, random_split)

# ========================================================================
# Notebook cell 7
# ========================================================================
if DATA_PATH:
    dataset_path = Path(DATA_PATH)
else:
    candidates = sorted(path for path in Path("/kaggle/input").rglob("*.csv")
                        if path.name.lower() == "phiusiil_phishing_url_dataset.csv")
    if len(candidates) != 1:
        raise RuntimeError("Add the PhiUSIIL dataset on Kaggle, or set DATA_PATH to the exact CSV path.")
    dataset_path = candidates[0]

dataset_sha256 = file_hash(dataset_path)
raw = pd.read_csv(dataset_path, low_memory=False)
raw_shape = list(raw.shape)
X_url, X_webpage, y, hostnames, source_rows, quality = prepare_dataset(raw)
del raw

X_combined = pd.concat([X_url, X_webpage], axis=1)
feature_matrices = {"URL only": X_url, "Webpage only": X_webpage, "Combined": X_combined}
url_fingerprints = row_hash(X_url)
webpage_fingerprints = row_hash(X_webpage)
fingerprints = {
    "URL only": url_fingerprints,
    "Webpage only": webpage_fingerprints,
    "Combined": row_hash(X_combined),
}
groups = build_disjoint_groups(hostnames, url_fingerprints)
quality["connected_groups"] = int(np.unique(groups).size)
quality["largest_connected_group_rows"] = int(pd.Series(groups).value_counts().max())
# Audit feasibility of enforcing duplicate-free HTML groups simultaneously.
all_family_groups = build_disjoint_groups(pd.Series(groups), webpage_fingerprints)
quality["largest_group_if_also_merging_webpage_vectors"] = int(pd.Series(all_family_groups).value_counts().max())

quality_table = pd.DataFrame(quality.items(), columns=["item", "value"])
save_table(quality_table, "data_quality")
display(quality_table)

feature_definitions = {
    "url_length": "Length of hostname + path + query + fragment after normalization",
    "hostname_length": "Length of normalized hostname",
    "hostname_labels": "Number of dot-separated hostname labels; 1 for IP",
    "is_ip_address": "1 if hostname is an IP address",
    "hostname_digits": "Number of digit characters in hostname",
    "hostname_hyphens": "Number of hyphens in hostname",
    "hostname_entropy": "Shannon character entropy of hostname, in bits",
    "tld_length": "Length of last hostname label; 0 for IP or a single label",
    "path_length": "Length of URL path, with root slash normalized",
    "path_depth": "Number of nonempty path segments",
    "path_digits": "Number of digits in the path",
    "query_length": "Length of URL query string",
    "query_parameters": "Number of nonempty ampersand-separated query elements",
    "fragment_length": "Length of URL fragment",
    "url_digits": "Number of digits in normalized URL payload",
    "url_letters": "Number of letter characters in normalized URL payload",
    "url_special_chars": "Number of characters other than letters or digits",
    "digit_ratio": "Digit count divided by normalized URL length",
    "letter_ratio": "Letter count divided by normalized URL length",
    "special_ratio": "Special-character count divided by normalized URL length",
    "dot_count": "Number of dots in normalized URL payload",
    "hyphen_count": "Number of hyphens in normalized URL payload",
    "underscore_count": "Number of underscores in normalized URL payload",
    "encoded_octets": "Number of percent-encoded byte tokens",
    "has_userinfo": "1 if URL includes user information in authority",
    "has_port": "1 if URL includes an explicit port",
}
feature_schema = pd.DataFrame([
    {"feature": name, "group": "URL", "definition": feature_definitions[name], "source": "Computed from raw URL"}
    for name in FEATURE_NAMES
] + [
    {"feature": name, "group": "Webpage", "definition": "Direct numeric webpage attribute", "source": "PhiUSIIL CSV"}
    for name in WEBPAGE_FEATURES
])
save_table(feature_schema, "feature_schema")

class_distribution = pd.DataFrame({
    "class": ["Legitimate", "Phishing"],
    "original": [quality["original_legitimate"], quality["original_phishing"]],
    "clean": [quality["usable_legitimate"], quality["usable_phishing"]],
})
save_table(class_distribution, "class_distribution")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
class_distribution.set_index("class")[["original", "clean"]].plot.bar(ax=ax, rot=0, color=["#8AA9CB", "#264B73"])
for container in ax.containers:
    ax.bar_label(container, fmt="%d", padding=5, fontsize=9)
ax.set_ylim(0, class_distribution[["original", "clean"]].max().max() * 1.18)
ax.set_ylabel("Number of URLs")
ax.set_title("Class distribution before and after cleaning")
save_figure(fig, "01_class_distribution")

# ========================================================================
# Notebook cell 9
# ========================================================================
from itertools import combinations

PRIMARY_PROTOCOL = "Grouped (hostname + URL features)"
RANDOM_PROTOCOL = "Random stratified"
splits = {PRIMARY_PROTOCOL: grouped_split(y, groups, SEED), RANDOM_PROTOCOL: random_split(y, SEED)}
primary = splits[PRIMARY_PROTOCOL]
train, validation, test = (primary[name] for name in ("train", "validation", "test"))
development = np.r_[train, validation]


def test_overlap_count(values, fit_rows, evaluation_rows):
    return int(np.isin(values[evaluation_rows], np.unique(values[fit_rows])).sum())


summary_rows = []
overlap_rows = []
row_manifest = pd.DataFrame({"clean_row_index": np.arange(len(y)), "source_csv_row_index": source_rows})
for protocol, parts in splits.items():
    all_rows = np.concatenate(list(parts.values()))
    assert np.array_equal(np.sort(all_rows), np.arange(len(y))), "Invalid partition of cleaned rows"
    split_name = np.empty(len(y), dtype=object)
    for name, indices in parts.items():
        split_name[indices] = name
        part_y = y.iloc[indices]
        assert set(part_y.unique()) == {0, 1}, f"{protocol}/{name} must contain both classes"
        summary_rows.append({
            "protocol": protocol, "split": name, "rows": len(indices),
            "share_pct": 100 * len(indices) / len(y),
            "phishing": int(part_y.sum()), "legitimate": int(len(indices) - part_y.sum()),
            "phishing_pct": 100 * float(part_y.mean()),
            "hostnames": int(hostnames.iloc[indices].nunique()),
            "connected_groups": int(np.unique(groups[indices]).size),
        })
    manifest_col = "grouped_split" if protocol == PRIMARY_PROTOCOL else "random_split"
    row_manifest[manifest_col] = split_name

    for left, right in combinations(parts, 2):
        a, b = parts[left], parts[right]
        host_overlap = len(set(hostnames.iloc[a]) & set(hostnames.iloc[b]))
        vector_overlap = int(np.intersect1d(url_fingerprints[a], url_fingerprints[b]).size)
        component_overlap = int(np.intersect1d(groups[a], groups[b]).size)
        overlap_rows.append({
            "protocol": protocol, "pair": f"{left} / {right}",
            "common_hostnames": host_overlap, "common_url_vectors": vector_overlap,
            "common_connected_groups": component_overlap,
            "common_webpage_vectors": int(np.intersect1d(webpage_fingerprints[a], webpage_fingerprints[b]).size),
        })
        if protocol == PRIMARY_PROTOCOL:
            assert host_overlap == vector_overlap == component_overlap == 0, "Group leakage detected"

split_summary = pd.DataFrame(summary_rows)
split_overlap = pd.DataFrame(overlap_rows)
save_table(split_summary, "split_summary")
save_table(split_overlap, "split_overlap")
save_table(row_manifest, "split_manifest")
display(split_summary.round(3))
display(split_overlap)

training_description = X_combined.iloc[train].describe().T.rename_axis("feature").reset_index()
save_table(training_description, "training_feature_statistics")

primary_distribution = split_summary.loc[split_summary["protocol"].eq(PRIMARY_PROTOCOL)]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.bar(primary_distribution["split"], primary_distribution["legitimate"], color="#4772A3", label="Legitimate")
ax.bar(primary_distribution["split"], primary_distribution["phishing"],
       bottom=primary_distribution["legitimate"], color="#CF704D", label="Phishing")
ax.set_ylabel("Number of URLs")
ax.set_title("Primary grouped train / validation / test split")
ax.legend()
save_figure(fig, "02_grouped_split")

# ========================================================================
# Notebook cell 11
# ========================================================================
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# Fixed initial configurations for this group's experiment.
INITIAL_MODELS = {
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1200, random_state=SEED),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=18, n_jobs=N_JOBS, random_state=SEED),
    "Linear SVM": LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=SEED),
}


def make_pipeline(model_name, parameters=None, feature_percentile=100):
    estimator = clone(INITIAL_MODELS[model_name])
    if parameters:
        estimator.set_params(**parameters)
    steps = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("variance", VarianceThreshold()),
        ("feature_selection", SelectPercentile(f_classif, percentile=feature_percentile)),
    ]
    if model_name in {"Logistic Regression", "Linear SVM"}:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def selected_columns(pipeline, columns):
    variable = np.asarray(columns)[pipeline.named_steps["variance"].get_support()]
    return variable[pipeline.named_steps["feature_selection"].get_support()].tolist()


def evaluate(pipeline, X, y_true):
    start = time.perf_counter()
    predicted = pipeline.predict(X)
    if hasattr(pipeline, "predict_proba"):
        score = pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]
        score_kind = "phishing_probability"
    else:
        score = pipeline.decision_function(X)
        score_kind = "decision_score"
    elapsed = time.perf_counter() - start
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "average_precision": float(average_precision_score(y_true, score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predict_seconds": float(elapsed),
    }
    return metrics, predicted, score, score_kind


def fit_evaluate(model_name, X, fit_rows, evaluation_rows, parameters=None, feature_percentile=100):
    pipeline = make_pipeline(model_name, parameters, feature_percentile)
    print(f"Training {model_name} | {len(fit_rows):,} rows | {X.shape[1]} inputs | {parameters or {}} | select={feature_percentile}%", flush=True)
    start = time.perf_counter()
    pipeline.fit(X.iloc[fit_rows], y.iloc[fit_rows])
    fit_seconds = time.perf_counter() - start
    metrics, predicted, score, score_kind = evaluate(pipeline, X.iloc[evaluation_rows], y.iloc[evaluation_rows])
    metrics.update({"fit_seconds": float(fit_seconds),
                    "input_features": X.shape[1], "retained_features": len(selected_columns(pipeline, X.columns))})
    return pipeline, metrics, predicted, score, score_kind


metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "fp", "fn"]
validation_rows = []
for group_name, matrix in feature_matrices.items():
    for model_name in INITIAL_MODELS:
        _, metrics, _, _, _ = fit_evaluate(model_name, matrix, train, validation)
        validation_rows.append({"feature_group": group_name, "model": model_name, **metrics})

validation_models = pd.DataFrame(validation_rows).sort_values("f1", ascending=False, kind="stable")
save_table(validation_models, "validation_models")
display(validation_models[["feature_group", "model", *metric_columns, "fit_seconds"]].round(6))
winner = validation_models.iloc[0]["model"]
winner_group = validation_models.iloc[0]["feature_group"]
X_main = feature_matrices[winner_group]
main_feature_names = X_main.columns.tolist()
url_winner = validation_models.loc[validation_models["feature_group"].eq("URL only")].iloc[0]["model"]
print("Selected family and feature group by validation phishing F1:", winner, winner_group)
print("URL-only family for prediction when webpage features are unavailable:", url_winner)

# ========================================================================
# Notebook cell 13
# ========================================================================
# Only the model family selected on validation is tuned.
PARAMETER_TRIALS = {
    "Logistic Regression": [{"C": 0.1}, {"C": 10.0}, {"class_weight": "balanced"}],
    "Decision Tree": [{"max_depth": 12, "min_samples_leaf": 5},
                      {"max_depth": 20, "min_samples_leaf": 2}, {"min_samples_leaf": 5}],
    "Random Forest": [{"max_depth": 12, "min_samples_leaf": 3},
                      {"max_depth": None, "min_samples_leaf": 2},
                      {"n_estimators": 150, "max_depth": 24}],
    "Linear SVM": [{"C": 0.1}, {"C": 10.0}, {"class_weight": "balanced"}],
}

winner_initial_validation = validation_models.loc[validation_models["model"].eq(winner) &
                                                 validation_models["feature_group"].eq(winner_group)].iloc[0].to_dict()
tuning_rows = [{"trial": "initial", "parameters": "{}", "selection_percentile": 100,
                **winner_initial_validation}]
best_parameters = {}
best_percentile = 100
best_validation_f1 = float(winner_initial_validation["f1"])

trials = [(parameters, 100) for parameters in PARAMETER_TRIALS[winner]]
trials.extend([({}, 75), ({}, 50)])
for number, (parameters, percentile) in enumerate(trials, start=1):
    _, metrics, _, _, _ = fit_evaluate(winner, X_main, train, validation,
                                       parameters=parameters, feature_percentile=percentile)
    tuning_rows.append({"trial": f"trial_{number}", "model": winner, "feature_group": winner_group,
                        "parameters": json.dumps(parameters, sort_keys=True),
                        "selection_percentile": percentile, **metrics})
    # Keep the earlier configuration on a tie; the test set has not been used.
    if metrics["f1"] > best_validation_f1:
        best_validation_f1 = metrics["f1"]
        best_parameters = parameters.copy()
        best_percentile = percentile

tuning_results = pd.DataFrame(tuning_rows)
save_table(tuning_results, "validation_tuning")
display(tuning_results[["trial", "model", "parameters", "selection_percentile", "retained_features", "f1", "recall", "fit_seconds"]].round(6))
print("Locked model configuration:", winner, winner_group, best_parameters, best_percentile, "validation F1", best_validation_f1)

# ========================================================================
# Notebook cell 15
# ========================================================================
# The model family and tuning choices were locked before opening this test set.
initial_test_rows = []
initial_scores = {}
for model_name in INITIAL_MODELS:
    fitted, metrics, predictions, scores, score_kind = fit_evaluate(model_name, X_main, development, test)
    initial_test_rows.append({"model": model_name, "feature_group": winner_group, **metrics})
    initial_scores[model_name] = scores
    if model_name == winner:
        initial_winner_model = fitted
        initial_winner_metrics = metrics.copy()
        initial_winner_predictions = predictions
        initial_winner_scores = scores
        initial_winner_score_kind = score_kind

initial_test_results = pd.DataFrame(initial_test_rows)
save_table(initial_test_results, "test_model_comparison")
display(initial_test_results[["model", *metric_columns, "fit_seconds"]].round(6))

configuration_changed = bool(best_parameters) or best_percentile != 100
if configuration_changed:
    final_model, final_metrics, final_predictions, final_scores, final_score_kind = fit_evaluate(
        winner, X_main, development, test, parameters=best_parameters, feature_percentile=best_percentile)
else:
    final_model = initial_winner_model
    final_metrics = initial_winner_metrics.copy()
    final_predictions = initial_winner_predictions
    final_scores = initial_winner_scores
    final_score_kind = initial_winner_score_kind

tuning_comparison = pd.DataFrame([
    {"configuration": "Initial", "model": winner, "feature_group": winner_group, "parameters": "{}", "selection_percentile": 100,
     **initial_winner_metrics},
    {"configuration": "Selected after tuning", "model": winner, "feature_group": winner_group,
     "parameters": json.dumps(best_parameters, sort_keys=True), "selection_percentile": best_percentile,
     **final_metrics},
])
save_table(tuning_comparison, "test_tuning_comparison")
display(tuning_comparison[["configuration", "model", "selection_percentile", *metric_columns]].round(6))

save_table(pd.DataFrame([{"model": winner, "feature_group": winner_group, "protocol": PRIMARY_PROTOCOL, **final_metrics}]), "final_model_metrics")
print(f"FINAL MODEL: {winner} | {winner_group} | Accuracy={final_metrics['accuracy']:.8f} | F1={final_metrics['f1']:.8f}")

fit_predictions = final_model.predict(X_main.iloc[development])
generalization = pd.DataFrame([
    {"split": "Train + validation (fitting data)", "rows": len(development),
     "accuracy": accuracy_score(y.iloc[development], fit_predictions),
     "f1": f1_score(y.iloc[development], fit_predictions)},
    {"split": "Grouped test", "rows": len(test), "accuracy": final_metrics["accuracy"], "f1": final_metrics["f1"]},
])
save_table(generalization, "fit_test_comparison")

test_predictions = pd.DataFrame({
    "source_csv_row_index": source_rows[test], "y_true_phishing": y.iloc[test].to_numpy(),
    "y_pred_phishing": final_predictions, "score": final_scores, "score_kind": final_score_kind,
})
save_table(test_predictions, "final_test_predictions")

# Optional URL-only prediction mode uses its own validation-selected initial model.
if winner_group == "URL only":
    url_model = final_model
    url_metrics = final_metrics.copy()
    url_winner = winner
else:
    url_model, url_metrics, _, _, _ = fit_evaluate(url_winner, X_url, development, test)
save_table(pd.DataFrame([{"model": url_winner, "feature_group": "URL only", **url_metrics}]), "url_only_model_metrics")
print(f"URL-ONLY MODEL: {url_winner} | Accuracy={url_metrics['accuracy']:.8f} | F1={url_metrics['f1']:.8f}")

# ========================================================================
# Notebook cell 17
# ========================================================================
# Section 4.3: same estimator parameters, same split, all non-constant features in each group.
feature_group_rows = []
for group_name, matrix in feature_matrices.items():
    if group_name == winner_group and best_percentile == 100:
        group_metrics = final_metrics.copy()
        group_model = final_model
    elif group_name == "URL only" and winner_group != "URL only" and winner == url_winner and not best_parameters:
        group_metrics = url_metrics.copy()
        group_model = url_model
    else:
        group_model, group_metrics, _, _, _ = fit_evaluate(winner, matrix, development, test,
                                                           parameters=best_parameters, feature_percentile=100)
    retained_fingerprints = row_hash(matrix[selected_columns(group_model, matrix.columns)])
    feature_group_rows.append({
        "feature_group": group_name, "model": winner, "selection_percentile": 100,
        "test_rows": len(test),
        "test_rows_with_vector_in_fit": test_overlap_count(fingerprints[group_name], development, test),
        "test_rows_with_retained_vector_in_fit": test_overlap_count(retained_fingerprints, development, test),
        **group_metrics,
    })

feature_group_results = pd.DataFrame(feature_group_rows)
save_table(feature_group_results, "test_feature_groups")
display(feature_group_results[["feature_group", "input_features", "retained_features",
                               "test_rows_with_vector_in_fit", *metric_columns]].round(6))

# ========================================================================
# Notebook cell 19
# ========================================================================
# Section 4.4: compare the same locked main model under two partition protocols.
random_parts = splits[RANDOM_PROTOCOL]
random_development = np.r_[random_parts["train"], random_parts["validation"]]
random_test = random_parts["test"]
random_model, random_metrics, _, _, _ = fit_evaluate(winner, X_main, random_development, random_test,
                                                     parameters=best_parameters, feature_percentile=best_percentile)
primary_retained_hashes = row_hash(X_main[selected_columns(final_model, main_feature_names)])
random_retained_hashes = row_hash(X_main[selected_columns(random_model, main_feature_names)])
main_fingerprints = fingerprints[winner_group]

split_comparison = pd.DataFrame([
    {"protocol": PRIMARY_PROTOCOL, "model": winner, "feature_group": winner_group, "fit_rows": len(development), "test_rows": len(test),
     "test_phishing": int(y.iloc[test].sum()),
     "test_rows_with_hostname_in_fit": int(hostnames.iloc[test].isin(set(hostnames.iloc[development])).sum()),
     "test_rows_with_url_vector_in_fit": test_overlap_count(url_fingerprints, development, test),
     "test_rows_with_vector_in_fit": test_overlap_count(main_fingerprints, development, test),
     "test_rows_with_retained_vector_in_fit": test_overlap_count(primary_retained_hashes, development, test), **final_metrics},
    {"protocol": RANDOM_PROTOCOL, "model": winner, "feature_group": winner_group, "fit_rows": len(random_development), "test_rows": len(random_test),
     "test_phishing": int(y.iloc[random_test].sum()),
     "test_rows_with_hostname_in_fit": int(hostnames.iloc[random_test].isin(set(hostnames.iloc[random_development])).sum()),
     "test_rows_with_url_vector_in_fit": test_overlap_count(url_fingerprints, random_development, random_test),
     "test_rows_with_vector_in_fit": test_overlap_count(main_fingerprints, random_development, random_test),
     "test_rows_with_retained_vector_in_fit": test_overlap_count(random_retained_hashes, random_development, random_test), **random_metrics},
])
save_table(split_comparison, "test_split_comparison")
display(split_comparison[["protocol", "test_rows", "test_rows_with_hostname_in_fit",
                          "test_rows_with_vector_in_fit", *metric_columns]].round(6))

# ========================================================================
# Notebook cell 21
# ========================================================================
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve


def plot_comparison(frame, category, title, filename):
    fig, ax = plt.subplots(figsize=(max(7.0, 2.6 * len(frame)), 4.7))
    x = np.arange(len(frame))
    width = 0.34
    accuracy_bars = ax.bar(x - width / 2, frame["accuracy"], width, color="#507CA9", label="Accuracy")
    f1_bars = ax.bar(x + width / 2, frame["f1"], width, color="#CB734D", label="F1 (phishing)")
    for bars in (accuracy_bars, f1_bars):
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    ax.set_xticks(x, frame[category], rotation=12, ha="right")
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower right")
    save_figure(fig, filename)


plot_comparison(initial_test_results, "model", "Comparison of four classifiers on grouped test", "03_model_comparison")
plot_comparison(feature_group_results, "feature_group", "Influence of feature groups", "04_feature_groups")
plot_comparison(split_comparison, "protocol", "Influence of data partition protocol", "05_split_comparison")
plot_comparison(tuning_comparison, "configuration", "Initial and selected model configuration", "06_tuning_comparison")

fig, ax = plt.subplots(figsize=(6.3, 5.3))
ConfusionMatrixDisplay.from_predictions(y.iloc[test], final_predictions, labels=[0, 1],
                                       display_labels=["Legitimate", "Phishing"], cmap="Blues",
                                       values_format=",d", ax=ax, colorbar=False)
ax.set_title(f"Final model: {winner}")
save_figure(fig, "07_final_confusion_matrix")

curves = dict(initial_scores)
if configuration_changed:
    curves[winner + " (selected)"] = final_scores
fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
for name, scores in curves.items():
    fpr, tpr, _ = roc_curve(y.iloc[test], scores)
    precision, recall, _ = precision_recall_curve(y.iloc[test], scores)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y.iloc[test], scores):.4f})")
    axes[1].plot(recall, precision, label=f"{name} ({average_precision_score(y.iloc[test], scores):.4f})")
axes[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
axes[1].axhline(y.iloc[test].mean(), ls="--", color="gray", lw=1)
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (AUC)")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves (AP)")
axes[0].legend(loc="lower right", fontsize=8)
axes[1].legend(loc="lower left", fontsize=8)
save_figure(fig, "08_roc_pr_curves")

error_analysis = pd.DataFrame([{"model": row["model"], "configuration": "Initial", **{k: row[k] for k in ("tn", "fp", "fn", "tp")}}
                               for row in initial_test_rows] +
                              [{"model": winner, "configuration": "Selected", **{k: final_metrics[k] for k in ("tn", "fp", "fn", "tp")}}])
error_analysis["false_positive_rate"] = error_analysis["fp"] / (error_analysis["fp"] + error_analysis["tn"])
error_analysis["false_negative_rate"] = error_analysis["fn"] / (error_analysis["fn"] + error_analysis["tp"])
save_table(error_analysis, "test_error_analysis")
display(error_analysis.round(6))

variable_features = np.asarray(main_feature_names)[final_model.named_steps["variance"].get_support()]
anova_scores = dict(zip(variable_features, final_model.named_steps["feature_selection"].scores_))
retained_names = selected_columns(final_model, main_feature_names)
selection_table = pd.DataFrame({
    "feature": main_feature_names,
    "kept_after_variance": [name in anova_scores for name in main_feature_names],
    "anova_f_score": [anova_scores.get(name, np.nan) for name in main_feature_names],
    "selected": [name in retained_names for name in main_feature_names],
})
save_table(selection_table, "selected_model_features")

# Post-hoc explanation after locking the model; these values are never used for tuning.
importance_ids = np.random.default_rng(SEED).choice(test, size=min(3000, len(test)), replace=False)
permutation = permutation_importance(final_model, X_main.iloc[importance_ids], y.iloc[importance_ids],
                                     scoring="f1", n_repeats=3, random_state=SEED, n_jobs=1)
importance = pd.DataFrame({"feature": main_feature_names, "mean_f1_drop": permutation.importances_mean,
                           "std": permutation.importances_std}).sort_values("mean_f1_drop", ascending=False)
save_table(importance, "permutation_importance")
display(importance.head(12).round(6))
top_importance = importance.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.2, 5.4))
ax.barh(top_importance["feature"], top_importance["mean_f1_drop"], xerr=top_importance["std"], color="#507CA9", alpha=0.9)
ax.axvline(0, color="gray", lw=0.8)
ax.set_xlabel("Mean decrease in phishing F1 after permutation")
ax.set_title("Post-hoc importance of model features (grouped test subset)")
save_figure(fig, "09_feature_importance")

# ========================================================================
# Notebook cell 23
# ========================================================================
predictor_path = MODEL_DIR / "predict_url.py"
shutil.copyfile(SRC / "predict_url.py", predictor_path)
artifacts.append(predictor_path)

# ========================================================================
# Notebook cell 24
# ========================================================================
model_path = MODEL_DIR / "phishing_model.joblib"
joblib.dump(final_model, model_path, compress=3)
artifacts.append(model_path)
if winner_group == "URL only":
    url_model_path = model_path
else:
    url_model_path = MODEL_DIR / "url_only_model.joblib"
    joblib.dump(url_model, url_model_path, compress=3)
    artifacts.append(url_model_path)

model_info = {
    "project": "Xây dựng hệ thống dự đoán và phân loại website khả nghi",
    "dataset": "PhiUSIIL Phishing URL Dataset (UCI #967)",
    "dataset_url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
    "dataset_reference": "A. Prasad and S. Chandra, Computers & Security, 136, 103545, 2024. doi:10.1016/j.cose.2023.103545",
    "dataset_file": dataset_path.name,
    "dataset_sha256": dataset_sha256,
    "raw_shape": raw_shape,
    "data_quality": quality,
    "random_seed": SEED,
    "python_version": platform.python_version(),
    "sklearn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "joblib_version": joblib.__version__,
    "feature_group": winner_group,
    "input_features": main_feature_names,
    "retained_features": retained_names,
    "webpage_features": WEBPAGE_FEATURES,
    "label_names": {"0": "legitimate", "1": "phishing"},
    "model_family": winner,
    "url_only_model": {"file": url_model_path.name, "model_family": url_winner,
                       "input_features": FEATURE_NAMES, "test_metrics": url_metrics},
    "estimator_parameters": final_model.named_steps["classifier"].get_params(),
    "tuning_changes": best_parameters,
    "feature_selection_percentile": best_percentile,
    "validation_f1": best_validation_f1,
    "selection_metric": "phishing F1",
    "score_kind": final_score_kind,
    "primary_split": PRIMARY_PROTOCOL,
    "split_algorithm": "StratifiedGroupKFold, first of five folds for each holdout; connected groups share hostname or full URL feature vector",
    "split_sizes": {name: len(indices) for name, indices in primary.items()},
    "test_rows_with_full_url_vector_in_fit": test_overlap_count(url_fingerprints, development, test),
    "test_rows_with_full_model_vector_in_fit": test_overlap_count(main_fingerprints, development, test),
    "test_rows_with_retained_model_vector_in_fit": test_overlap_count(primary_retained_hashes, development, test),
    "test_metrics": final_metrics,
}
info_path = MODEL_DIR / "model_info.json"
info_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
artifacts.append(info_path)

requirements_path = MODEL_DIR / "requirements.txt"
requirements_path.write_text("\n".join([
    f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}",
    f"pandas=={pd.__version__}", f"joblib=={joblib.__version__}",
]) + "\n", encoding="utf-8")
artifacts.append(requirements_path)

# Verify the saved pipeline and the public prediction entry point.
reloaded = joblib.load(model_path)
assert np.array_equal(reloaded.predict(X_main.iloc[test[:32]]), final_predictions[:32])
predictor_spec = importlib.util.spec_from_file_location("phiusiil_predictor", MODEL_DIR / "predict_url.py")
predictor = importlib.util.module_from_spec(predictor_spec)
predictor_spec.loader.exec_module(predictor)
demo_result = predictor.predict_url("https://example.org/", MODEL_DIR)
assert demo_result["label"] in (0, 1)
assert demo_result["feature_group"] == "URL only"
assert predictor.predict_url("http://www.example.org", MODEL_DIR)["label"] == demo_result["label"]
print("Demo prediction (reserved example URL):", demo_result)

# Verify the full prediction path on a held-out row, without displaying its URL.
raw_urls = pd.read_csv(dataset_path, usecols=lambda name: name.strip().lstrip("\ufeff") == "URL", dtype="string")
demo_index = int(test[0])
demo_url = raw_urls.iloc[int(source_rows[demo_index]), 0]
webpage_values = X_webpage.iloc[demo_index].to_dict()
main_demo = predictor.predict_url(demo_url, MODEL_DIR, webpage_features=webpage_values)
assert main_demo["label"] == int(final_predictions[0])
assert main_demo["feature_group"] == winner_group
assert np.isclose(main_demo[final_score_kind], final_scores[0])
inference_check = {"reserved_url_demo": demo_result,
                   "held_out_row_main_model": {"actual_label": int(y.iloc[demo_index]), **main_demo},
                   "reloaded_predictions_match": True}
inference_path = OUT / "inference_verification.json"
inference_path.write_text(json.dumps(inference_check, ensure_ascii=False, indent=2), encoding="utf-8")
artifacts.append(inference_path)
print("Main model inference on a held-out row:", inference_check["held_out_row_main_model"])

readme = f"""# PhiUSIIL – kết quả thực nghiệm của nhóm

**Đề tài:** Xây dựng hệ thống dự đoán và phân loại website khả nghi

Mô hình chính được chọn theo F1 validation trong 12 tổ hợp của bốn thuật toán và ba nhóm đặc trưng.
26 đặc trưng cấu trúc URL được tự trích xuất; 26 đặc trưng trang web dùng giá trị số trực tiếp từ CSV.
Chế độ URL-only sử dụng riêng bộ trích xuất URL và bộ phân loại được chọn trên validation.

## Kết quả lần chạy

- Số mẫu sau làm sạch: {len(y):,}.
- Train / validation / test: {len(train):,} / {len(validation):,} / {len(test):,}.
- Mô hình được chọn theo F1 validation: {winner}, nhóm {winner_group}.
- Accuracy test: {final_metrics['accuracy']:.8f}; F1 phishing test: {final_metrics['f1']:.8f}.
- Accuracy chế độ URL-only: {url_metrics['accuracy']:.8f}; F1: {url_metrics['f1']:.8f}.
- Số mẫu test có hostname hoặc vector URL đầy đủ đã có trong train + validation: 0.
- Số mẫu test có vector đầu vào mô hình đầy đủ đã có trong train + validation: {model_info['test_rows_with_full_model_vector_in_fit']:,}.
- Số mẫu test có vector các đặc trưng được giữ lại đã có trong train + validation: {model_info['test_rows_with_retained_model_vector_in_fit']:,}.

## Sử dụng mô hình

Các gói cần thiết và phiên bản đã dùng được ghi trong `model/requirements.txt`. Nên dùng
cùng phiên bản scikit-learn khi nạp tệp joblib hoặc chạy lại notebook trên môi trường mới.

```bash
python model/predict_url.py "https://example.org/"
```

Nếu đã có các đặc trưng số của trang web theo schema `webpage_features` trong `model_info.json`,
truyền thêm `--webpage-features PATH_TO_JSON`. Mô hình chính được dùng cho nhóm đầu vào đã chọn;
khi đầu vào chỉ có URL, dùng chế độ URL-only. HTML được cung cấp từ dữ liệu đã trích xuất trước.
Nhãn 0 = legitimate, 1 = phishing. `phishing_probability` là xác suất do bộ phân loại ước lượng;
`decision_score` là điểm quyết định. Phân loại thực tế có thể khác nhãn dự đoán.

## Bảng dùng cho báo cáo

| Mục | Tệp CSV trong `tables/` |
|---|---|
| 3.2–3.3 | `data_quality.csv`, `split_summary.csv`, `split_overlap.csv`, `split_manifest.csv` |
| 3.4 | `feature_schema.csv`, `selected_model_features.csv`, `training_feature_statistics.csv` |
| 4.2 | `validation_models.csv`, `test_model_comparison.csv` |
| 4.3 | `test_feature_groups.csv` |
| 4.4 | `test_split_comparison.csv` |
| 4.5 | `validation_tuning.csv`, `test_tuning_comparison.csv` |
| 4.6 | `final_model_metrics.csv`, `test_error_analysis.csv`, `fit_test_comparison.csv`, `permutation_importance.csv` |

Các hình PNG/PDF nằm trong `figures/`. Mô hình, bộ trích xuất đặc trưng, mã dự đoán và
metadata nằm trong `model/`. `split_manifest.csv` dùng chỉ số dòng gốc CSV (bắt đầu từ 0).

Kết quả đo trên PhiUSIIL. Cách chia nghiêm ngặt giữ hostname đã chuẩn hóa và vector
26 đặc trưng URL đầy đủ trong cùng một tập. Các subdomain khác nhau vẫn có thể thuộc
cùng tên miền đăng ký. `data_quality.csv` ghi kích thước nhóm lớn nhất nếu đồng thời
gộp thêm vector HTML giống nhau. Các bảng thí nghiệm ghi riêng phần trùng vector HTML
và vector đầu vào sau lựa chọn đặc trưng. Kết quả so sánh chia random là mô tả trên
các mẫu của cùng bộ dữ liệu.

Nguồn: A. Prasad and S. Chandra, Computers & Security, vol. 136, art. 103545, 2024,
doi:10.1016/j.cose.2023.103545; https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset.
"""
readme_path = OUT / "README.md"
readme_path.write_text(readme, encoding="utf-8")
artifacts.append(readme_path)

archive_path = WORK / "PhiUSIIL_Independent_Model_Results.zip"
with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
    for artifact in sorted(set(artifacts)):
        archive.write(artifact, artifact.relative_to(OUT))
with ZipFile(archive_path) as archive:
    assert archive.testzip() is None
    assert "model/phishing_model.joblib" in archive.namelist()
    assert "model/predict_url.py" in archive.namelist()
print(f"Exported {len(set(artifacts))} files: {archive_path}")
