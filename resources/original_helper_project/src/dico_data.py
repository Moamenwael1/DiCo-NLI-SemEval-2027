"""Data loading, label mapping, pair grouping and leakage checks for DiCo-NLI Track 1.

No torch needed here, so it can be tested on any machine.

Rules enforced by this module (see reports/experiment_plan.md):
  * Training code only reads `*_participant_labeled.csv`. It never reads a `reference.csv` for training.
    (`load_participant` refuses a file that has the reference-only `reverse_pair_id` column.)
  * Label order and the reversal operator come from the OFFICIAL package (evaluation_functions.labels),
    so notebooks and scorer can never disagree.
  * NEGATIVE_OTHER has no reverse label. It is never mapped to anything here.
  * Reverse partners are found from `pair_id` (present in participant files): two rows with the same
    pair_id are the two directions of one source pair; a lone row must be NEGATIVE_OTHER.
"""
from __future__ import annotations

import os
import random

import pandas as pd

from evaluation_functions.labels import ALL_LABELS, REVERSIBLE_LABELS, reverse_label

# ---- labels -----------------------------------------------------------------------------------
LABELS = list(ALL_LABELS)  # official order: EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
NEG = "NEGATIVE_OTHER"

REV_LABELS = list(REVERSIBLE_LABELS)                 # the 3 labels that have a reverse
REV_COLS = [LABEL2ID[l] for l in REV_LABELS]         # their column positions in the 4-way logits
# REV_PERM[k] = position (inside REV_LABELS) of the reverse of REV_LABELS[k]. It is an involution.
REV_PERM = [REV_LABELS.index(reverse_label(l)) for l in REV_LABELS]

PARTICIPANT_COLUMNS = ["instance_id", "pair_id", "text1_lang", "text2_lang", "text1", "text2", "label"]
FILENAMES = {
    "train_participant": "dico_nli_train_track1_participant_labeled.csv",
    "dev_participant": "dico_nli_dev_track1_participant_labeled.csv",
    "dev_reference": "dico_nli_dev_track1_reference.csv",          # used ONLY for official dev scoring
    "dev_template": "dico_nli_dev_track1_submission_template.csv",
}


# ---- locating files ---------------------------------------------------------------------------
def find_data_files(search_roots):
    """Find the four allowed Track-1 files by exact file name under the given folders.

    The train *reference* file is deliberately not looked for: it is never needed.
    """
    found = {}
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for key, name in FILENAMES.items():
                if key not in found and name in files:
                    found[key] = os.path.join(dirpath, name)
    missing = [FILENAMES[k] for k in FILENAMES if k not in found]
    if missing:
        raise FileNotFoundError(f"Could not find these files under {list(search_roots)}: {missing}")
    return found


# ---- loading ----------------------------------------------------------------------------------
def load_participant(path):
    """Read a participant_labeled CSV as strings (keep_default_na=False so text like 'NA' survives)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "reverse_pair_id" in df.columns:
        raise ValueError(f"{path} has 'reverse_pair_id': that is a reference file, not allowed as model data.")
    if list(df.columns) != PARTICIPANT_COLUMNS:
        raise ValueError(f"Unexpected columns in {path}: {list(df.columns)}")
    bad = sorted(set(df.label) - set(LABELS))
    if bad:
        raise ValueError(f"Unknown labels in {path}: {bad}")
    if df.instance_id.duplicated().any():
        raise ValueError(f"Duplicate instance_id in {path}")
    return df


def build_units(df):
    """Group rows into training units using `pair_id` only.

    Returns a list of tuples of row positions:
      (i, j)  = the two directions of one reversible source pair (labels must be official reverses),
      (i,)    = a single NEGATIVE_OTHER row (it has no reverse partner).
    Raises if the data violates this structure, so silent leakage / bad pairs cannot slip through.
    """
    groups = {}
    for pos, pid in enumerate(df.pair_id):
        groups.setdefault(pid, []).append(pos)
    units = []
    for pid, pos in groups.items():
        if len(pos) == 1:
            if df.label.iloc[pos[0]] != NEG:
                raise ValueError(f"pair_id {pid}: lone row must be {NEG}")
            units.append((pos[0],))
        elif len(pos) == 2:
            a, b = pos
            la, lb = df.label.iloc[a], df.label.iloc[b]
            if la == NEG or lb == NEG or lb != reverse_label(la):
                raise ValueError(f"pair_id {pid}: labels {la}/{lb} are not official reverses")
            if not (df.text1.iloc[a] == df.text2.iloc[b] and df.text2.iloc[a] == df.text1.iloc[b]):
                raise ValueError(f"pair_id {pid}: texts are not swapped")
            units.append((a, b))
        else:
            raise ValueError(f"pair_id {pid}: {len(pos)} rows (expected 1 or 2)")
    return units


def derive_reference(df, units):
    """Make an official-format reference table (instance_id,pair_id,reverse_pair_id,label) from a
    PARTICIPANT file. Used only to score the internal validation split with the official scorer."""
    out = []
    for u in units:
        for k, pos in enumerate(u):
            rev = df.instance_id.iloc[u[1 - k]] if len(u) == 2 else ""
            out.append((df.instance_id.iloc[pos], df.pair_id.iloc[pos], rev, df.label.iloc[pos]))
    return pd.DataFrame(out, columns=["instance_id", "pair_id", "reverse_pair_id", "label"])


def grouped_split(units, val_frac, seed):
    """Split whole units (= whole pair_ids) into train/val. Both directions always stay together."""
    rng = random.Random(seed)
    idx = list(range(len(units)))
    rng.shuffle(idx)
    n_val = int(round(val_frac * len(units)))
    val_idx = set(idx[:n_val])
    train_units = [u for i, u in enumerate(units) if i not in val_idx]
    val_units = [u for i, u in enumerate(units) if i in val_idx]
    return train_units, val_units


def flatten(units):
    return [p for u in units for p in u]


# ---- audits -----------------------------------------------------------------------------------
def leakage_report(train_df, dev_df):
    """Train/dev overlap checks (printed in the notebooks)."""
    tr_key = train_df.text1 + " ||| " + train_df.text2
    dv_key = dev_df.text1 + " ||| " + dev_df.text2
    tr_labels = dict(zip(tr_key, train_df.label))
    overlap = [k for k in dv_key if k in tr_labels]
    agree = sum(1 for k, l in zip(dv_key, dev_df.label) if k in tr_labels and tr_labels[k] == l)
    dup = train_df.assign(key=tr_key)
    dup = dup[dup.key.duplicated(keep=False)]
    return {
        "pair_id_overlap_train_dev": len(set(train_df.pair_id) & set(dev_df.pair_id)),
        "instance_id_overlap_train_dev": len(set(train_df.instance_id) & set(dev_df.instance_id)),
        "dev_rows_with_exact_text_pair_in_train": len(overlap),
        "...of_which_same_label": agree,
        "train_rows_sharing_text_pair_with_another_train_row": len(dup),
        "train_text_pairs_with_conflicting_labels": int((dup.groupby("key").label.nunique() > 1).sum()),
    }
