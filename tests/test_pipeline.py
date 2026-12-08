import csv
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from url_features import FEATURE_NAMES, analyze_url, extract_url_features
from data_preparation import (WEBPAGE_FEATURES, prepare_dataset, row_hash,
                              build_disjoint_groups, grouped_split, random_split)


class URLFeatureTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(extract_url_features("http://www.example.org/"),
                         extract_url_features("https://example.org"))
        self.assertEqual(analyze_url("https://WWW.Example.Org/a")[0], "example.org")

    def test_feature_vector(self):
        features = extract_url_features("https://example.org/docs/guide?id=3&type=1#notes")
        self.assertEqual(list(features), FEATURE_NAMES)
        self.assertEqual(len(features), 26)
        self.assertEqual(features["path_depth"], 2)
        self.assertEqual(features["query_parameters"], 2)
        self.assertAlmostEqual(sum(features[k] for k in ("digit_ratio", "letter_ratio", "special_ratio")), 1.0)

    def test_bad_urls(self):
        for value in ("", "https://", "ftp://example.org", "https://example.org/not valid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                extract_url_features(value)


class DataTests(unittest.TestCase):
    def test_dedup_and_label_mapping(self):
        rows = [
            {"URL": "https://example.org/a", "label": 1},
            {"URL": "https://example.org/a", "label": 1},
            {"URL": "https://example.net/b", "label": 0},
        ]
        for idx, row in enumerate(rows):
            row.update({name: idx + j for j, name in enumerate(WEBPAGE_FEATURES)})
        url, web, y, hosts, source_rows, quality = prepare_dataset(pd.DataFrame(rows))
        self.assertEqual(quality["exact_url_duplicates_removed"], 1)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(url.shape, (2, 26))
        self.assertEqual(web.shape, (2, 26))

    def test_connected_groups(self):
        hosts = pd.Series(["a.example", "a.example", "b.example", "c.example", "d.example"])
        vectors = np.array([10, 20, 20, 30, 40], dtype=np.uint64)
        groups = build_disjoint_groups(hosts, vectors)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])
        self.assertNotEqual(groups[2], groups[3])
        self.assertNotEqual(groups[3], groups[4])

    def test_splits(self):
        y = pd.Series(np.tile([0, 1], 100))
        groups = np.repeat(np.arange(100), 2)
        for split in (grouped_split(y, groups, 42), random_split(y, 42)):
            self.assertEqual(set(split), {"train", "validation", "test"})
            all_ids = np.concatenate(list(split.values()))
            self.assertEqual(sorted(all_ids.tolist()), list(range(len(y))))
            for inds in split.values():
                self.assertEqual(set(y.iloc[inds]), {0, 1})
        split = grouped_split(y, groups, 42)
        parts = [set(groups[ids]) for ids in split.values()]
        self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


class ReportTests(unittest.TestCase):
    def test_confusion_metrics(self):
        with (ROOT / "results/report_run/final_model_metrics.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
        total = sum((tn, fp, fn, tp))
        self.assertEqual(total, 46718)
        self.assertEqual(total, int(row["test_rows"]))
        self.assertEqual(tn + tp, 46644)
        self.assertAlmostEqual(float(row["accuracy"]), (tn + tp) / total, places=7)
        self.assertAlmostEqual(float(row["precision_phishing"]), tp / (tp + fp), places=7)
        self.assertAlmostEqual(float(row["recall_phishing"]), tp / (tp + fn), places=7)
        self.assertAlmostEqual(float(row["f1_phishing"]), 2 * tp / (2 * tp + fp + fn), places=7)


if __name__ == "__main__":
    unittest.main()
