"""Thin wrappers around the OFFICIAL scorer (evaluation_functions/). No metric is re-implemented here.

All Weighted F1 / SoftCons / HardCons numbers in this project come from
`evaluation_functions.scorer.score_files` (or the equivalent official CLI).
"""
from __future__ import annotations

import subprocess
import sys

import pandas as pd

from evaluation_functions.scorer import score_files


def write_predictions(instance_ids, labels, path):
    """Write a prediction file in the exact official format: two columns, instance_id,label."""
    df = pd.DataFrame({"instance_id": list(instance_ids), "label": list(labels)})
    df.to_csv(path, index=False)
    return df


def official_score(reference_csv, predictions_csv, output_dir=None):
    """Run the official scorer in-process. Returns the full report as a dict.
    If output_dir is given, also writes scores.json / scores.txt there (same as the CLI)."""
    report = score_files(reference_csv, predictions_csv, output_dir=output_dir,
                         write_outputs=output_dir is not None)
    return report.to_dict()


def official_cli(project_root, reference_csv, predictions_csv, output_dir):
    """Run the official command-line scorer exactly as documented:
    python3 -m evaluation_functions --gold ... --predictions ... --output-dir ..."""
    cmd = [sys.executable, "-m", "evaluation_functions", "--gold", str(reference_csv),
           "--predictions", str(predictions_csv), "--output-dir", str(output_dir)]
    res = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"official scorer failed: {res.stderr}")
    return res.stdout


def flat_scores(report):
    """The three official scores plus two diagnostics."""
    return {
        "weighted_f1": report["weighted_f1"],
        "soft_cons": report["soft_cons"],
        "hard_cons": report["hard_cons"],
        "macro_f1": report["classification"]["macro_f1"],
        "accuracy": report["classification"]["accuracy"],
        "reversible_pairs": report["consistency"]["reversible_pairs"],
    }


def selection_value(scores, metric):
    """Value used to pick the best epoch. 'mean3' = average of the three official scores."""
    if metric == "mean3":
        return (scores["weighted_f1"] + scores["soft_cons"] + scores["hard_cons"]) / 3
    return scores[metric]


def per_class_df(report):
    rows = [m for m in report["classification"]["per_label"].values()]
    return pd.DataFrame(rows)[["label", "support", "precision", "recall", "f1"]]


def confusion_df(report):
    cm = report["classification"]["confusion_matrix"]  # gold -> predicted -> count
    return pd.DataFrame(cm).T  # rows = gold, columns = predicted
