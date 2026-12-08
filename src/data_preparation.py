import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from url_features import FEATURE_NAMES, analyze_url


# Direct numeric webpage attributes supplied by PhiUSIIL.
# Exclude similarity scores and all text/identifier fields.
WEBPAGE_FEATURES = """
LineOfCode LargestLineLength HasTitle HasFavicon Robots IsResponsive
NoOfURLRedirect NoOfSelfRedirect HasDescription NoOfPopup NoOfiFrame
HasExternalFormSubmit HasSocialNet HasSubmitButton HasHiddenFields
HasPasswordField Bank Pay Crypto HasCopyrightInfo NoOfImage NoOfCSS
NoOfJS NoOfSelfRef NoOfEmptyRef NoOfExternalRef
""".split()


def prepare_dataset(raw):
    raw = raw.copy()
    raw.columns = raw.columns.str.strip().str.lstrip("\ufeff")
    if not raw.columns.is_unique:
        raise ValueError("CSV contains duplicate column names")
    required = {"URL", "label", *WEBPAGE_FEATURES}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    original_label = pd.to_numeric(raw["label"], errors="coerce")
    if original_label.isna().any() or set(original_label.unique()) != {0, 1}:
        raise ValueError("Expected original labels 0=phishing, 1=legitimate")
    quality = {
        "original_rows": len(raw),
        "original_legitimate": int(original_label.eq(1).sum()),
        "original_phishing": int(original_label.eq(0).sum()),
    }
    data = raw[["URL", *WEBPAGE_FEATURES]].copy()
    data["label"] = original_label.astype("int8")
    data["URL"] = data["URL"].astype("string").str.strip()
    empty = data["URL"].isna() | data["URL"].eq("")
    quality["empty_url_rows_removed"] = int(empty.sum())
    data = data.loc[~empty].copy()
    conflict = data.groupby("URL", sort=False)["label"].transform("nunique").gt(1)
    quality["conflicting_url_rows_removed"] = int(conflict.sum())
    data = data.loc[~conflict].copy()
    duplicate = data["URL"].duplicated()
    quality["exact_url_duplicates_removed"] = int(duplicate.sum())
    data = data.loc[~duplicate].copy()

    # Extract once per URL; invalid inputs are counted and excluded explicitly.
    valid = np.zeros(len(data), dtype=bool)
    matrix = np.empty((len(data), len(FEATURE_NAMES)), dtype="float32")
    hostnames = np.empty(len(data), dtype=object)
    for row, url in enumerate(data["URL"].array):
        try:
            host, features = analyze_url(url)
        except ValueError:
            continue
        matrix[row] = [features[name] for name in FEATURE_NAMES]
        hostnames[row] = host
        valid[row] = True

    quality["invalid_or_unsupported_url_rows_removed"] = int((~valid).sum())
    data = data.loc[valid].copy()
    source_rows = data.index.to_numpy()
    X_url = pd.DataFrame(matrix[valid], columns=FEATURE_NAMES)
    X_web = (data[WEBPAGE_FEATURES].apply(pd.to_numeric, errors="coerce")
             .replace([np.inf, -np.inf], np.nan).astype("float32").reset_index(drop=True))
    y = (1 - data["label"]).astype("int8").reset_index(drop=True)
    hosts = pd.Series(hostnames[valid], name="normalized_hostname", dtype="string")
    assert set(y.unique()) == {0, 1}
    assert len(X_url) == len(X_web) == len(y) == len(hosts)
    quality.update({
        "usable_rows": len(y),
        "usable_legitimate": int(y.eq(0).sum()),
        "usable_phishing": int(y.eq(1).sum()),
        "unique_normalized_hostnames": int(hosts.nunique()),
        "repeated_url_feature_rows": int(X_url.duplicated().sum()),
        "missing_webpage_values": int(X_web.isna().sum().sum()),
        "url_features": X_url.shape[1],
        "webpage_features": X_web.shape[1],
    })
    return X_url, X_web, y, hosts, source_rows, quality


def row_hash(frame):
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def build_disjoint_groups(hosts, url_fingerprints):
    """Connect rows sharing a normalized hostname OR an exact URL feature vector."""
    host_codes, unique_hosts = pd.factorize(hosts, sort=False)
    parents = np.arange(len(unique_hosts), dtype=np.int64)
    sizes = np.ones(len(unique_hosts), dtype=np.int64)

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def union(first, second):
        root_a, root_b = find(first), find(second)
        if root_a == root_b:
            return
        if sizes[root_a] < sizes[root_b]:
            root_a, root_b = root_b, root_a
        parents[root_b] = root_a
        sizes[root_a] += sizes[root_b]

    first_host = {}
    for host, fingerprint in zip(host_codes, url_fingerprints):
        earlier_host = first_host.setdefault(fingerprint, host)
        if earlier_host != host:
            union(earlier_host, host)
    roots = [find(host) for host in host_codes]
    groups, _ = pd.factorize(np.asarray(roots, dtype=np.int64), sort=False)
    return groups


def grouped_split(y, groups, seed):
    """Target 64/16/20 using two group-stratified five-fold splits."""
    indices = np.arange(len(y))
    first = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    development, test = next(first.split(indices, y, groups))
    second = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_rel, val_rel = next(second.split(development, y.iloc[development], groups[development]))
    return {"train": development[train_rel], "validation": development[val_rel], "test": test}


def random_split(y, seed):
    indices = np.arange(len(y))
    development, test = train_test_split(indices, test_size=0.20, stratify=y, random_state=seed)
    train, validation = train_test_split(development, test_size=0.20,
                                         stratify=y.iloc[development], random_state=seed + 1)
    return {"train": train, "validation": validation, "test": test}