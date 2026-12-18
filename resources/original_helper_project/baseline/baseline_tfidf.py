"""Baseline: TF-IDF + Logistic Regression (order-aware word features). CPU only, ~seconds.

Trains on dico_nli_train_track1_participant_labeled.csv, predicts dev, scores with the OFFICIAL scorer.
Usage (from the project root):  python baseline/baseline_tfidf.py --data-dir <folder with the CSVs>
Features: TF-IDF of words only in text1 ('A:'), only in text2 ('B:'), shared ('S:'), plus length/overlap numbers.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from dico_data import find_data_files, load_participant
from dico_scoring import official_score, flat_scores, per_class_df, write_predictions

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--out-dir", default=os.path.join(ROOT, "baseline"))
args = ap.parse_args()
D = find_data_files([args.data_dir])
tr, dv = load_participant(D["train_participant"]), load_participant(D["dev_participant"])
template_ids = pd.read_csv(D["dev_template"], dtype=str, keep_default_na=False).instance_id.tolist()
assert dv.instance_id.tolist() == template_ids

def doc(df):
    rows = []
    for t1, t2 in zip(df.text1.str.lower().str.split(), df.text2.str.lower().str.split()):
        s1, s2 = set(t1), set(t2)
        rows.append((" ".join("A:" + w for w in t1 if w not in s2), " ".join("B:" + w for w in t2 if w not in s1),
                     " ".join("S:" + w for w in t1 if w in s2),
                     [len(t1) - len(t2), len(s1 - s2), len(s2 - s1), len(s1 & s2) / max(1, len(s1 | s2))]))
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows], float)

t0 = time.time()
vs = [TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True) for _ in range(3)]
def X(df, fit):
    d = doc(df)
    return sp.hstack([(v.fit_transform if fit else v.transform)(d[i]) for i, v in enumerate(vs)] + [sp.csr_matrix(d[3])]).tocsr()
Xt = X(tr, True)
clf = LogisticRegression(C=3.0, max_iter=2000, class_weight="balanced", random_state=42).fit(Xt, tr.label)
train_time = time.time() - t0
pred_path = os.path.join(args.out_dir, "dev_tfidf_lr.csv")
write_predictions(template_ids, clf.predict(X(dv, False)), pred_path)
rep = official_score(D["dev_reference"], pred_path, output_dir=os.path.join(args.out_dir, "official_scores"))
summary = {"model_tag": "tfidf_lr", "experiment": "baseline", "seed": 42, "train_time_sec": train_time,
           "dev_scores": flat_scores(rep)}
json.dump(summary, open(os.path.join(args.out_dir, "tfidf_summary.json"), "w"), indent=2)
print(json.dumps(summary["dev_scores"], indent=2)); print(per_class_df(rep).round(3).to_string(index=False))
