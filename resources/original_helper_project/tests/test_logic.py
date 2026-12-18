"""CPU-only tests of everything that does not need torch / a GPU.

Run from the project root:
    python tests/test_logic.py --data-dir <folder containing the DiCo-NLI CSV files>
(or set DICO_DATA_DIR). Each test prints PASS; any failure raises.
"""
import argparse, csv, json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

import numpy as np
import pandas as pd
from evaluation_functions.io import read_reference_file
from evaluation_functions.validation import validate_reference_records
from dico_data import (FILENAMES, ID2LABEL, LABEL2ID, LABELS, REV_COLS, REV_LABELS, REV_PERM, build_units,
                       derive_reference, find_data_files, flatten, grouped_split, leakage_report, load_participant)
from dico_scoring import official_cli, official_score, flat_scores

DATA = {}


def test_label_order_and_reversal():
    assert LABELS == ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
    assert [ID2LABEL[i] for i in range(4)] == LABELS and LABEL2ID["NEGATIVE_OTHER"] == 3
    assert REV_LABELS == ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"] and REV_COLS == [0, 1, 2]
    assert REV_PERM == [0, 2, 1]                       # EQ->EQ, FORWARD<->BACKWARD
    assert all(REV_PERM[REV_PERM[k]] == k for k in range(3)), "Rev must be an involution"
    assert 3 not in REV_COLS, "NEGATIVE_OTHER must never be part of the reversal"


def test_files_and_loading():
    tr, dv = load_participant(DATA["train_participant"]), load_participant(DATA["dev_participant"])
    assert tr.shape == (3042, 7) and dv.shape == (660, 7)
    try:
        load_participant(DATA["dev_reference"])
    except ValueError:
        pass
    else:
        raise AssertionError("a reference file must be rejected as model data")
    tpl = pd.read_csv(DATA["dev_template"], dtype=str, keep_default_na=False)
    assert list(tpl.columns) == ["instance_id", "label"] and (tpl.label == "").all()
    assert tpl.instance_id.tolist() == dv.instance_id.tolist()


def test_units_match_official_reverse_pair_id():
    """Partners derived from pair_id (participant file) must equal the official reverse_pair_id."""
    dv = load_participant(DATA["dev_participant"])
    units = build_units(dv)
    assert len(units) == 277 + 106 and sum(len(u) == 2 for u in units) == 277
    derived = derive_reference(dv, units)
    official = pd.read_csv(DATA["dev_reference"], dtype=str, keep_default_na=False)[
        ["instance_id", "pair_id", "reverse_pair_id", "label"]]
    m = derived.merge(official, on="instance_id", suffixes=("_d", "_o"))
    assert len(m) == len(derived) == 660
    for c in ["pair_id", "reverse_pair_id", "label"]:
        assert (m[c + "_d"] == m[c + "_o"]).all(), c
    # the derived reference must pass the official reference validation
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "ref.csv"); derived.to_csv(p, index=False)
        validate_reference_records(read_reference_file(p))
    tr = load_participant(DATA["train_participant"])
    tu = build_units(tr)
    assert len(tu) == 1282 + 478 and sum(len(u) == 2 for u in tu) == 1282


def test_grouped_split_no_leak():
    tr = load_participant(DATA["train_participant"])
    units = build_units(tr)
    a, b = grouped_split(units, 0.1, 13)
    assert len(a) + len(b) == len(units) and abs(len(b) - round(0.1 * len(units))) <= 1
    pa = {tr.pair_id.iloc[p] for p in flatten(a)}; pb = {tr.pair_id.iloc[p] for p in flatten(b)}
    assert not (pa & pb)
    assert grouped_split(units, 0.1, 13) == (a, b), "split must be deterministic"


def test_leakage_report_values():
    r = leakage_report(load_participant(DATA["train_participant"]), load_participant(DATA["dev_participant"]))
    assert r["pair_id_overlap_train_dev"] == 0 and r["instance_id_overlap_train_dev"] == 0
    assert r["dev_rows_with_exact_text_pair_in_train"] == 7 and r["train_text_pairs_with_conflicting_labels"] == 1


def test_consistency_loss_index_logic_numpy():
    """Numpy mirror of the loss formula: zero when P(x_rev) is exactly Rev(P(x)), positive otherwise.
    (Checks the REV_PERM / REV_COLS index logic. The torch implementation is NOT executed here.)"""
    def sym_kl(la, lb):
        pa = np.exp(la - np.logaddexp.reduce(la)); pb = np.exp(lb - np.logaddexp.reduce(lb))
        pb = pb[REV_PERM]
        return 0.5 * (np.sum(pa * (np.log(pa) - np.log(pb))) + np.sum(pb * (np.log(pb) - np.log(pa))))
    za = np.array([0.3, 2.0, -1.0, 5.0])                       # NEGATIVE_OTHER logit (index 3) is ignored
    zb = np.array([0.3, -1.0, 2.0, -7.0])                      # FORWARD/BACKWARD swapped
    assert abs(sym_kl(za[REV_COLS], zb[REV_COLS])) < 1e-12
    zb_bad = np.array([0.3, 2.0, -1.0, 0.0])                   # same direction both times = inconsistent
    assert sym_kl(za[REV_COLS], zb_bad[REV_COLS]) > 0.5


def _write_ref_and_pred(tmp, ref_rows, pred_rows):
    rp, pp = os.path.join(tmp, "ref.csv"), os.path.join(tmp, "pred.csv")
    pd.DataFrame(ref_rows, columns=["instance_id", "pair_id", "reverse_pair_id", "label"]).to_csv(rp, index=False)
    pd.DataFrame(pred_rows, columns=["instance_id", "label"]).to_csv(pp, index=False)
    return rp, pp


def test_official_scorer_rules_on_tiny_cases():
    """Hand-built cases that pin down how the OFFICIAL scorer treats NEGATIVE_OTHER and wrong directions."""
    ref = [("a1", "a", "a2", "FORWARD_ENTAILMENT"), ("a2", "a", "a1", "BACKWARD_ENTAILMENT"), ("n1", "n", "", "NEGATIVE_OTHER")]
    cases = {  # predictions for a1, a2, n1  ->  (soft, hard)
        ("FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"): (1.0, 1.0),
        ("EQUIVALENCE", "EQUIVALENCE", "NEGATIVE_OTHER"): (1.0, 0.0),            # consistent but wrong
        ("FORWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"): (0.0, 0.0),
        ("NEGATIVE_OTHER", "NEGATIVE_OTHER", "NEGATIVE_OTHER"): (0.0, 0.0),      # NEG on a reversible pair is NOT consistent
        ("BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "EQUIVALENCE"): (1.0, 0.0),  # n1 row is excluded from Soft/Hard
    }
    for preds, (soft, hard) in cases.items():
        with tempfile.TemporaryDirectory() as t:
            rp, pp = _write_ref_and_pred(t, ref, list(zip(["a1", "a2", "n1"], preds)))
            s = flat_scores(official_score(rp, pp))
            assert (s["soft_cons"], s["hard_cons"], s["reversible_pairs"]) == (soft, hard, 1), (preds, s)


def test_official_cli_perfect_and_baseline():
    ref = DATA["dev_reference"]
    dv = pd.read_csv(ref, dtype=str, keep_default_na=False)
    with tempfile.TemporaryDirectory() as t:
        pp = os.path.join(t, "gold_as_pred.csv"); dv[["instance_id", "label"]].to_csv(pp, index=False)
        official_cli(ROOT, ref, pp, os.path.join(t, "out"))
        txt = open(os.path.join(t, "out", "scores.txt")).read()
        assert "weighted_f1: 1.000000000000" in txt and "soft_cons: 1.000000000000" in txt and "hard_cons: 1.000000000000" in txt
    base = os.path.join(ROOT, "baseline", "dev_tfidf_lr.csv")
    p = pd.read_csv(base, dtype=str, keep_default_na=False)
    tpl = pd.read_csv(DATA["dev_template"], dtype=str, keep_default_na=False)
    assert list(p.columns) == ["instance_id", "label"] and p.instance_id.tolist() == tpl.instance_id.tolist()
    s = flat_scores(official_score(ref, base))
    assert abs(s["weighted_f1"] - 0.6122657823) < 1e-9 and abs(s["soft_cons"] - 0.8050541516) < 1e-9


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DICO_DATA_DIR"))
    a = ap.parse_args()
    DATA.update(find_data_files([a.data_dir]))
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("PASS", t.__name__)
    print(f"\nall {len(tests)} tests passed")
