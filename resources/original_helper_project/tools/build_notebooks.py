"""Generates the three Colab notebooks (plain nbformat-4 JSON, no extra dependency).

Run from the project root:   python tools/build_notebooks.py
The notebooks are the deliverable; this script only exists so 01 and 02 stay identical except for the model.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


# ------------------------------------------------------------------------------------------------
SETUP = '''
import os, sys, glob, zipfile

IN_COLAB = "google.colab" in sys.modules
SOURCE = "upload"                  # "upload": pick the ZIP files from your computer when asked
                                   # "drive" : read them from a Google Drive folder (set DRIVE_FOLDER)
DRIVE_FOLDER = "MyDrive/dico_nli"  # only for SOURCE="drive": a Drive folder that holds the ZIP files

if IN_COLAB:
    WORK = "/content"
    os.chdir(WORK)
    SEARCH_DIRS = [WORK]
    if SOURCE == "drive":
        from google.colab import drive
        drive.mount("/content/drive")
        SEARCH_DIRS.append(f"/content/drive/{DRIVE_FOLDER}")
    PROJECT, DATA_DIR = f"{WORK}/dico_nli_colab", f"{WORK}/dico_nli_data"

    def _zips():
        return [z for d in SEARCH_DIRS for z in glob.glob(os.path.join(d, "*.zip"))]

    def _has(zpath, suffix):
        try:
            with zipfile.ZipFile(zpath) as z:
                return any(n.endswith(suffix) for n in z.namelist())
        except zipfile.BadZipFile:
            return False

    def _find_zip(suffix):   # newest matching ZIP wins (so a re-uploaded, fixed project ZIP is used)
        hits = [z for z in _zips() if _has(z, suffix)]
        return max(hits, key=os.path.getmtime) if hits else None

    need_project = not os.path.isfile(f"{PROJECT}/src/dico_data.py")
    need_data = not glob.glob(f"{DATA_DIR}/**/dico_nli_train_track1_participant_labeled.csv", recursive=True)
    if SOURCE == "upload" and ((need_project and not _find_zip("src/dico_data.py")) or
                               (need_data and not _find_zip("dico_nli_train_track1_participant_labeled.csv"))):
        from google.colab import files
        print("Select BOTH files in the dialog: dico_nli_colab.zip (the project) and DATA_NLP_Project.zip (the data).")
        files.upload()                                   # files are saved into /content
    z = _find_zip("src/dico_data.py")
    if z:                      # always refresh the code from the newest project ZIP (outputs/ is not touched)
        zipfile.ZipFile(z).extractall(WORK)
    assert os.path.isfile(f"{PROJECT}/src/dico_data.py"), "dico_nli_colab.zip not found (upload it, or check DRIVE_FOLDER)."
    if need_data:
        z = _find_zip("dico_nli_train_track1_participant_labeled.csv")
        assert z, "The data ZIP (DATA_NLP_Project.zip) was not found."
        zipfile.ZipFile(z).extractall(DATA_DIR)
    # outputs of earlier sessions (dico_outputs_*.zip) are restored, so runs can resume / be compared
    for z in [z for z in _zips() if os.path.basename(z).startswith("dico_outputs_")]:
        zipfile.ZipFile(z).extractall(PROJECT)
else:   # running locally (not in Colab): project root is the parent of notebooks/, data folder from DICO_DATA_DIR
    PROJECT = os.path.dirname(os.getcwd()) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    DATA_DIR = os.environ.get("DICO_DATA_DIR", "")
    SEARCH_DIRS = [PROJECT]

for p in (PROJECT, f"{PROJECT}/src"):
    if p not in sys.path:
        sys.path.insert(0, p)
import dico_data, dico_scoring, dico_utils
DATA = dico_data.find_data_files([DATA_DIR])
OUT_ROOT = os.path.join(PROJECT, "outputs")
print("Project folder:", PROJECT)
for k, v in DATA.items():
    print(f"  {k:18s} {v}")
'''

# ------------------------------------------------------------------------------------------------
LOSS_MD = r'''
## Step 6 – The consistency-aware loss (read this once)

**Why.** DiCo-NLI scores a model on *pairs*: if it says `FORWARD_ENTAILMENT` for (A, B), it should say
`BACKWARD_ENTAILMENT` for (B, A). Ordinary training treats the two directions as unrelated rows.
The consistency loss adds a penalty when the model's two answers for the same pair disagree.

**Standard loss (cross-entropy, CE).** For every row *i* with gold label *y_i* and model probabilities *P_i*:

$$\mathrm{CE} = -\frac{1}{N}\sum_i \log P_i[y_i]$$

**Consistency term (CONS).** Take only *reversible pairs* (both directions have a gold label in
EQUIVALENCE / FORWARD / BACKWARD). For a pair (x, x_rev) let *P_x* be the model's probabilities over just those
3 labels (softmax of the 3 logits) and let *Rev* swap the FORWARD and BACKWARD entries (EQUIVALENCE stays):

$$\mathrm{CONS} = \frac{1}{|\text{pairs}|}\sum_{(x,x_{rev})} \tfrac12\Big[\mathrm{KL}\big(P_x \,\|\, \mathrm{Rev}(P_{x_{rev}})\big) + \mathrm{KL}\big(\mathrm{Rev}(P_{x_{rev}}) \,\|\, P_x\big)\Big]$$

**Total.**  $\mathcal{L} = \mathrm{CE} + \lambda\cdot\mathrm{CONS}$.   `λ = 0` is ordinary cross-entropy training.

**In plain words.** If the model is 80% sure "forward" for (A, B), it should be 80% sure "backward" for (B, A).
CONS measures how far apart those two opinions are (0 = perfectly mirrored); λ says how much we care about it.

**What it deliberately does not do.**
* `NEGATIVE_OTHER` has no defined reverse label, so it is **not mapped to anything**: its logit is simply left out of CONS and
  NEGATIVE_OTHER rows (which have no partner) only contribute to CE. No reverse augmentation is done for it.
* It does not directly optimise SoftCons/HardCons (those use argmax predictions). Whether it helps is an empirical question:
  we keep it only if the results in notebook 03 support it, and we report Weighted F1, SoftCons and HardCons separately.

Run the next cell to see the exact implementation (about 15 lines).
'''

LOSS_CODE = '''
import inspect
try:
    import dico_train
    print(inspect.getsource(dico_train.consistency_loss))
except Exception as e:      # e.g. torch/transformers not installed yet
    print("Could not import dico_train yet:", repr(e))
'''


def training_notebook(model_name, tag, display, extra_pip, hp_note):
    c = []
    c.append(md(f"""
# 01/02 – Fine-tune {display} for DiCo-NLI (Track 1, English)

This notebook trains **{display}** (`{model_name}`) on the DiCo-NLI Track 1 training data in two ways and scores
both with the **official scorer** (`evaluation_functions/`):

| Experiment | What changes |
|---|---|
| `ce` | plain cross-entropy (λ = 0) |
| `cons_lam1` | cross-entropy + consistency loss (λ = 1) |

Everything else (data, batches, seed, hyper-parameters) is identical, so any difference is due to the loss.

**What you need:** `dico_nli_colab.zip` (the project) and `DATA_NLP_Project.zip` (the data) on your computer or in Google Drive.

**Recommended order**
1. Runtime ▸ Change runtime type ▸ **T4 GPU**.
2. Run the cells one by one with `SMOKE_TEST = True` (default, a few minutes at most) to check that everything works.
3. Set `SMOKE_TEST = False` in Step 2 and run again from Step 2 for the real experiments
   (default: 2 experiments × 3 seeds, roughly 20–40 min on a T4; use `SEEDS = [42]` for a quicker first pass).
4. Download the outputs ZIP in the last step and keep it: notebook 03 compares everything.

**Honest status:** this notebook was written without access to a GPU and has **not been executed** by its author.
Nothing here is a result until you run it.
"""))
    c.append(md("## Step 1 – Check the GPU\nTraining without a GPU is very slow. If this cell stops with an error, switch the runtime to GPU and re-run."))
    c.append(code('''
import torch
ALLOW_CPU = False   # set True only for a tiny smoke test without GPU (very slow)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
else:
    print("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    if not ALLOW_CPU:
        raise RuntimeError("GPU required (set ALLOW_CPU = True to override).")
'''))
    c.append(md(f"""
## Step 2 – Settings
Change only what you need. `SMOKE_TEST = True` runs 1 epoch on ~100 training units and writes to `outputs_smoke/`
(never mixed with real results). {hp_note}

* `SELECTION = "internal_val"`: the best epoch is chosen on a 10% slice of the **training** data that is split by `pair_id`
  (both directions of a pair always stay together), so the official dev set stays untouched until the final evaluation.
  Use `"dev"` to choose the epoch on the official dev set instead (dev scores are then slightly optimistic; it is recorded in `summary.json`).
* `LAMBDAS = [0.0, 1.0]`: 0.0 = plain cross-entropy baseline, others = consistency weight λ. Add values (e.g. `[0.0, 0.5, 1.0, 2.0]`) for a λ sweep.
"""))
    c.append(code(f'''
MODEL_NAME = "{model_name}"
MODEL_TAG = "{tag}"            # output folder name

SMOKE_TEST = True             # <-- set to False for the real run
SEEDS = [42, 43, 44]          # use [42] for a quick first pass
LAMBDAS = [0.0, 1.0]          # 0.0 = cross-entropy only; 1.0 = consistency-aware

SELECTION = "internal_val"    # "internal_val" (dev untouched) or "dev"
SELECTION_METRIC = "weighted_f1"   # weighted_f1 | soft_cons | hard_cons | mean3

EPOCHS, BATCH_UNITS, MAX_LEN = 8, 16, 32
LR, WEIGHT_DECAY, WARMUP_RATIO, PATIENCE = 2e-5, 0.01, 0.1, 3

SAVE_MODEL_FIRST_SEED = True  # keep best-epoch weights for the first seed only (they are large)
SKIP_FINISHED = True          # skip runs whose summary.json already exists (lets you resume)
SAVE_TO_DRIVE = False         # also copy outputs (incl. model weights) to Google Drive in the last step
'''))
    c.append(md("## Step 3 – Install the few extra packages\nColab already has torch, pandas, scikit-learn and matplotlib."))
    c.append(code(f"!pip install -q {extra_pip}"))
    c.append(md("""
## Step 4 – Load the project and the data
Choose how to provide the files in the first lines of the next cell (`SOURCE`). With `"upload"` a file dialog opens: select
`dico_nli_colab.zip` **and** `DATA_NLP_Project.zip`. Only the four allowed Track-1 files are used:
train/dev `participant_labeled.csv` for data, dev `reference.csv` **only** for official scoring, and the dev submission template for the row order.
"""))
    c.append(code(SETUP))
    c.append(md("""
## Step 5 – Data checks (leakage, pairs, official scorer sanity)
This prints: sizes, label counts, how many rows form reversible pairs, train/dev overlap, and checks that the official scorer works
(feeding the dev gold labels as predictions must give 1.0 / 1.0 / 1.0).
"""))
    c.append(code('''
import pandas as pd, tempfile, os
train_df = dico_data.load_participant(DATA["train_participant"])
dev_df = dico_data.load_participant(DATA["dev_participant"])
print("train rows:", len(train_df), "| dev rows:", len(dev_df))
print("train labels:", train_df.label.value_counts().to_dict())
print("dev labels  :", dev_df.label.value_counts().to_dict())
tu, du = dico_data.build_units(train_df), dico_data.build_units(dev_df)
print("train units: %d reversible pairs + %d NEGATIVE_OTHER rows" % (sum(len(u) == 2 for u in tu), sum(len(u) == 1 for u in tu)))
print("dev units  : %d reversible pairs + %d NEGATIVE_OTHER rows" % (sum(len(u) == 2 for u in du), sum(len(u) == 1 for u in du)))
print("leakage report:", dico_data.leakage_report(train_df, dev_df))
print("label order  :", dico_data.LABELS)
print("reverse perm :", dico_data.REV_LABELS, "->", [dico_data.REV_LABELS[i] for i in dico_data.REV_PERM])

with tempfile.TemporaryDirectory() as t:
    p = os.path.join(t, "gold_as_pred.csv")
    dico_scoring.write_predictions(dev_df.instance_id, dev_df.label, p)
    print("official scorer sanity (gold as predictions):", dico_scoring.flat_scores(dico_scoring.official_score(DATA["dev_reference"], p)))
'''))
    c.append(md(LOSS_MD))
    c.append(code(LOSS_CODE))
    c.append(md(f"""
## Step 7 – Train
For each λ in `LAMBDAS` and each seed the cell trains {display}, picks the best epoch, writes dev predictions in the official format
(`instance_id,label`) and scores them with the official scorer. Per epoch it prints training loss (total / CE / CONS) and validation loss.

Outputs go to `outputs/{tag}/<experiment>/seed<N>/`: `log.csv` (all epoch metrics incl. dev), `dev_predictions.csv`, `dev_probabilities.csv`,
`scores.json` + `scores.txt` (official), `summary.json` (config, best epoch, time, seed), optional `model/`.

If Colab disconnects, reconnect and re-run from Step 1: finished runs are skipped when `SKIP_FINISHED = True` and their
outputs were restored (see Step 9: upload the downloaded outputs ZIP or use Drive).
"""))
    c.append(code('''
import os, json
from dico_train import RunConfig, run_experiment

eff_root = OUT_ROOT + ("_smoke" if SMOKE_TEST else "")
seeds = SEEDS[:1] if SMOKE_TEST else SEEDS
if SMOKE_TEST:
    print(">>> SMOKE TEST: 1 epoch, ~100 units. These numbers mean NOTHING. Set SMOKE_TEST = False for real runs. <<<")

all_summaries = []
for lam in LAMBDAS:
    for seed in seeds:
        cfg = RunConfig(model_name=MODEL_NAME, model_tag=MODEL_TAG, lam=lam, seed=seed, max_len=MAX_LEN,
                        epochs=EPOCHS, batch_units=BATCH_UNITS, lr=LR, weight_decay=WEIGHT_DECAY,
                        warmup_ratio=WARMUP_RATIO, patience=PATIENCE, selection=SELECTION,
                        selection_metric=SELECTION_METRIC, save_model=(SAVE_MODEL_FIRST_SEED and seed == SEEDS[0]),
                        smoke_test=SMOKE_TEST, out_root=OUT_ROOT)
        done = os.path.join(eff_root, MODEL_TAG, cfg.experiment, f"seed{seed}", "summary.json")
        if SKIP_FINISHED and os.path.exists(done):
            print("skip (finished):", done)
            all_summaries.append(json.load(open(done)))
            continue
        all_summaries.append(run_experiment(cfg, DATA))
print("done:", len(all_summaries), "runs")
'''))
    c.append(md("## Step 8 – Quick look at the results\nThis table is only a first look (official scorer numbers, dev set). The full comparison, per-class metrics and confusion matrices are in notebook 03."))
    c.append(code('''
import pandas as pd
import matplotlib.pyplot as plt
runs = dico_utils.collect_runs(eff_root)
rows = [{"experiment": r["experiment"], "seed": r["seed"], "best_epoch": r["best_epoch"],
         "train_time_s": round(r["train_time_sec"]), **{k: round(v, 4) for k, v in r["dev_scores"].items()
                                                         if k in ("weighted_f1", "soft_cons", "hard_cons")}}
        for r in runs if r["model_tag"] == MODEL_TAG]
table = pd.DataFrame(rows)
display(table)
if len(table):
    print(table.groupby("experiment")[["weighted_f1", "soft_cons", "hard_cons"]].agg(["mean", "std"]).round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=False)
for r in runs:
    if r["model_tag"] != MODEL_TAG:
        continue
    lg = pd.read_csv(os.path.join(r["run_dir"], "log.csv"))
    lab = f"{r['experiment']} s{r['seed']}"
    axes[0].plot(lg.epoch, lg.train_ce, label=lab)
    axes[1].plot(lg.epoch, lg["val_loss"] if "val_loss" in lg else lg.dev_loss, label=lab)
axes[0].set_title("training cross-entropy"); axes[1].set_title("validation loss (CE)" if SELECTION == "internal_val" else "dev loss (CE)")
for a in axes:
    a.set_xlabel("epoch")
axes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
'''))
    c.append(md(f"""
## Step 9 – Save / download
Creates `dico_outputs_{tag}.zip` (logs, predictions, scores; model weights are left out because they are large) and downloads it.
**Keep this ZIP**: upload it to notebook 03 (or put it in your Drive folder). Set `SAVE_TO_DRIVE = True` in Step 2 to also copy everything,
including model weights, to Drive (`DRIVE_FOLDER`; needs `SOURCE = "drive"` so Drive is mounted).
"""))
    c.append(code(f'''
if SMOKE_TEST:
    print("Smoke test finished. If it ran without errors, set SMOKE_TEST = False in Step 2 and run Steps 2-9 again.")
else:
    zip_path = os.path.join(os.path.dirname(OUT_ROOT) if not IN_COLAB else "/content", "dico_outputs_{tag}.zip")
    n = dico_utils.zip_outputs(OUT_ROOT, zip_path, tag=MODEL_TAG)
    print("zipped", n, "files ->", zip_path)
    if SAVE_TO_DRIVE:
        if IN_COLAB and not os.path.isdir("/content/drive/MyDrive"):
            from google.colab import drive
            drive.mount("/content/drive")
        print("copied to:", dico_utils.copy_to_drive(OUT_ROOT, f"/content/drive/{{DRIVE_FOLDER}}/results"))
    if IN_COLAB:
        from google.colab import files
        files.download(zip_path)
'''))
    return notebook(c)


# ------------------------------------------------------------------------------------------------
def comparison_notebook():
    c = []
    c.append(md("""
# 03 – Official evaluation and comparison

This notebook **re-scores every saved prediction file with the official scorer** and builds the comparison of all experiments.
It never trains anything and never invents numbers: an experiment with no saved results is shown as **NOT RUN**.

**What you need:** `dico_nli_colab.zip`, `DATA_NLP_Project.zip` and the outputs ZIPs from notebooks 01/02
(`dico_outputs_bert.zip`, `dico_outputs_deberta.zip`) — or run it in the same session after 01/02, or point it to the Drive folder.
No GPU needed (CPU runtime is fine).

Metric reminder (from the official scorer source): **Weighted F1** over all 4 labels; **SoftCons** = share of reversible pairs whose two predictions are
reverse-compatible (a `NEGATIVE_OTHER` prediction on a reversible pair is never consistent); **HardCons** = share of reversible pairs with both directions correct.
All three are dev-set scores; the hidden test set is not used.
"""))
    c.append(md("## Step 1 – Load the project, data and saved runs\nUpload the ZIPs when asked (see the first cell comments)."))
    c.append(code(SETUP))
    c.append(code('''
import os, json, glob, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
try:
    display
except NameError:
    display = print
runs = [r for r in dico_utils.collect_runs(OUT_ROOT) if not r.get("smoke_test")]
print(f"found {len(runs)} finished runs under {OUT_ROOT}")
display(pd.DataFrame([{k: r[k] for k in ("model_tag", "experiment", "seed", "best_epoch", "selection", "dev_used_for_selection")} for r in runs]))
OUT_CMP = os.path.join(OUT_ROOT, "comparison")
os.makedirs(OUT_CMP, exist_ok=True)
'''))
    c.append(md("""
## Step 2 – Official re-scoring of every run
Each run's `dev_predictions.csv` is scored again here with the official scorer (the same code the leaderboard uses) and compared with the numbers
written during training. The command-line version, exactly as in the task README, is shown for the first run.
"""))
    c.append(code('''
REF = DATA["dev_reference"]
per_seed, reports = [], {}
for r in runs:
    pred = os.path.join(r["run_dir"], "dev_predictions.csv")
    rep = dico_scoring.official_score(REF, pred)
    reports[(r["model_tag"], r["experiment"], r["seed"])] = rep
    s = dico_scoring.flat_scores(rep)
    drift = max(abs(s[k] - r["dev_scores"][k]) for k in ("weighted_f1", "soft_cons", "hard_cons"))
    per_seed.append({"model": r["model_tag"], "experiment": r["experiment"], "seed": r["seed"],
                     "weighted_f1": s["weighted_f1"], "soft_cons": s["soft_cons"], "hard_cons": s["hard_cons"],
                     "macro_f1": s["macro_f1"], "accuracy": s["accuracy"],
                     "train_time_sec": r["train_time_sec"], "best_epoch": r["best_epoch"],
                     "dev_used_for_selection": r["dev_used_for_selection"], "mismatch_vs_training_log": drift})

# TF-IDF + Logistic Regression baseline (CPU; predictions shipped in baseline/)
tf_pred = os.path.join(PROJECT, "baseline", "dev_tfidf_lr.csv")
tf_sum = json.load(open(os.path.join(PROJECT, "baseline", "tfidf_summary.json")))
rep = dico_scoring.official_score(REF, tf_pred)
reports[("tfidf_lr", "baseline", 42)] = rep
s = dico_scoring.flat_scores(rep)
per_seed.append({"model": "tfidf_lr", "experiment": "baseline", "seed": 42, "weighted_f1": s["weighted_f1"],
                 "soft_cons": s["soft_cons"], "hard_cons": s["hard_cons"], "macro_f1": s["macro_f1"],
                 "accuracy": s["accuracy"], "train_time_sec": tf_sum["train_time_sec"], "best_epoch": np.nan,
                 "dev_used_for_selection": False, "mismatch_vs_training_log": 0.0})
per_seed = pd.DataFrame(per_seed)
print("max difference between re-scoring and training-time scores:", per_seed.mismatch_vs_training_log.max())
display(per_seed.round(4))

if runs:
    first = os.path.join(runs[0]["run_dir"], "dev_predictions.csv")
    print("\\nOfficial command-line scorer (python3 -m evaluation_functions --gold ... --predictions ... --output-dir ...) on the first run:")
    dico_scoring.official_cli(PROJECT, REF, first, os.path.join(OUT_CMP, "cli_check_first_run"))
    print(open(os.path.join(OUT_CMP, "cli_check_first_run", "scores.txt")).read())
'''))
    c.append(md("""
## Step 3 – Comparison table
One row per planned experiment. `n` is the number of seeds that were run; `±` is the standard deviation over seeds (shown only if n ≥ 2).
Experiments without saved results are marked **NOT RUN**. If `dev_used_for_selection` is true for a row, its dev scores are slightly optimistic.
"""))
    c.append(code('''
DISPLAY = {"tfidf_lr": "TF-IDF + LogReg", "bert": "BERT (bert-base-uncased)", "deberta": "DeBERTa-v3-base"}
PLANNED = [("tfidf_lr", "baseline"), ("bert", "ce"), ("deberta", "ce"), ("bert", "cons"), ("deberta", "cons")]

def fmt(x, n):
    return "NOT RUN" if n == 0 else (f"{x.mean():.4f}" + (f" ± {x.std(ddof=1):.4f}" if n > 1 else ""))

rows, numeric = [], []
for model, exp in PLANNED:
    sub = per_seed[(per_seed.model == model) & (per_seed.experiment.str.startswith(exp))]
    for e in (sorted(sub.experiment.unique()) or [exp]):
        g = sub[sub.experiment == e]
        n = len(g)
        row = {"Model": DISPLAY[model], "Experiment": e, "n": n,
               "Weighted F1": fmt(g.weighted_f1, n), "SoftCons": fmt(g.soft_cons, n), "HardCons": fmt(g.hard_cons, n),
               "Training time (s)": "NOT RUN" if n == 0 else f"{g.train_time_sec.mean():.1f}",
               "Best epoch": "NOT RUN" if n == 0 else ("n/a" if g.best_epoch.isna().all() else ", ".join(str(int(b)) for b in g.best_epoch)),
               "dev used for selection": "n/a" if n == 0 else str(bool(g.dev_used_for_selection.any()))}
        rows.append(row)
        numeric.append({"model": model, "experiment": e, "n": n,
                        **{f"{m}_{st}": (getattr(g, m).mean() if st == "mean" else (getattr(g, m).std(ddof=1) if n > 1 else np.nan)) if n else np.nan
                           for m in ("weighted_f1", "soft_cons", "hard_cons", "train_time_sec") for st in ("mean", "std")}})
table = pd.DataFrame(rows)
display(table)
table.to_csv(os.path.join(OUT_CMP, "comparison_table.csv"), index=False)
pd.DataFrame(numeric).to_csv(os.path.join(OUT_CMP, "comparison_numeric.csv"), index=False)
per_seed.to_csv(os.path.join(OUT_CMP, "per_seed_results.csv"), index=False)
json.dump({"table": rows, "numeric": numeric}, open(os.path.join(OUT_CMP, "comparison.json"), "w"), indent=2, default=float)
'''))
    c.append(md("""
## Step 4 – Did directional consistency improve?
Difference *(consistency-aware − cross-entropy)* of the seed means, for each model and each metric **separately**.
With only a few seeds this is descriptive; do not claim significance from it. A negative number means the consistency loss made that metric worse.
"""))
    c.append(code('''
delta_rows = []
for model in ("bert", "deberta"):
    base = per_seed[(per_seed.model == model) & (per_seed.experiment == "ce")]
    for e in sorted(per_seed[(per_seed.model == model) & per_seed.experiment.str.startswith("cons")].experiment.unique()):
        cons = per_seed[(per_seed.model == model) & (per_seed.experiment == e)]
        if len(base) == 0 or len(cons) == 0:
            continue
        d = {"model": model, "experiment": e, "n_seeds_ce": len(base), "n_seeds_cons": len(cons)}
        for m in ("weighted_f1", "soft_cons", "hard_cons"):
            d[f"delta_{m}"] = cons[m].mean() - base[m].mean()
        common = sorted(set(base.seed) & set(cons.seed))
        if common:
            for m in ("soft_cons", "hard_cons", "weighted_f1"):
                diffs = [cons[cons.seed == s_][m].iloc[0] - base[base.seed == s_][m].iloc[0] for s_ in common]
                d[f"seeds_where_{m}_improved"] = f"{sum(x > 0 for x in diffs)}/{len(diffs)}"
        delta_rows.append(d)
delta = pd.DataFrame(delta_rows)
if len(delta):
    display(delta.round(4))
    delta.to_csv(os.path.join(OUT_CMP, "consistency_effect.csv"), index=False)
else:
    print("NOT RUN: need both a cross-entropy ('ce') and a consistency ('cons_lam...') experiment for the same model.")
'''))
    c.append(md("## Step 5 – Plot: the three official scores per experiment\nBars are seed means, error bars are standard deviations (if more than one seed)."))
    c.append(code('''
num = pd.DataFrame(numeric)
num = num[num.n > 0]
if len(num):
    labels = [f"{DISPLAY[m].split(' (')[0]}\\n{e}" for m, e in zip(num.model, num.experiment)]
    x = np.arange(len(num)); w = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(num)), 4))
    for i, (m, name) in enumerate([("weighted_f1", "Weighted F1"), ("soft_cons", "SoftCons"), ("hard_cons", "HardCons")]):
        ax.bar(x + (i - 1) * w, num[f"{m}_mean"], w, yerr=num[f"{m}_std"].fillna(0), capsize=3, label=name)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("score (dev)")
    ax.set_title("Official dev scores"); ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT_CMP, "scores_comparison.png"), dpi=150); plt.show()
else:
    print("Nothing to plot yet.")
'''))
    c.append(md("## Step 6 – Per-class metrics and confusion matrices\nPer-class precision / recall / F1 (mean over seeds) and the confusion matrix summed over seeds (rows = gold, columns = predicted, shown row-normalised), all from the official scorer's report."))
    c.append(code('''
pc_rows, cms = [], {}
for (model, exp, seed), rep in reports.items():
    for _, r in dico_scoring.per_class_df(rep).iterrows():
        pc_rows.append({"model": model, "experiment": exp, "seed": seed, **r.to_dict()})
    cms.setdefault((model, exp), []).append(dico_scoring.confusion_df(rep))
pc = pd.DataFrame(pc_rows)
pc_mean = pc.groupby(["model", "experiment", "label"])[["precision", "recall", "f1", "support"]].mean().round(3)
display(pc_mean)
pc.to_csv(os.path.join(OUT_CMP, "per_class_metrics_per_seed.csv"), index=False)
pc_mean.to_csv(os.path.join(OUT_CMP, "per_class_metrics_mean.csv"))

keys = sorted(cms)
if keys:
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        cm = sum(cms[k]); norm = cm.div(cm.sum(axis=1), axis=0)
        ax.imshow(norm.values, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels([l.replace("_", "\\n") for l in cm.columns], fontsize=6); ax.set_yticklabels([l.replace("_", "\\n") for l in cm.index], fontsize=6)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if norm.values[i, j] > 0.5 else "black")
        ax.set_title(f"{k[0]} / {k[1]}", fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("gold")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_CMP, "confusion_matrices.png"), dpi=150); plt.show()
json.dump({f"{k[0]}/{k[1]}": sum(v).to_dict() for k, v in cms.items()}, open(os.path.join(OUT_CMP, "confusion_matrices_summed.json"), "w"), indent=2, default=int)
'''))
    c.append(md("## Step 7 – Training curves\nTraining CE and validation (or dev) loss per epoch, first seed of every neural run."))
    c.append(code('''
shown = set()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for r in runs:
    key = (r["model_tag"], r["experiment"])
    if key in shown:
        continue
    shown.add(key)
    lg = pd.read_csv(os.path.join(r["run_dir"], "log.csv"))
    lab = f"{key[0]}/{key[1]}"
    axes[0].plot(lg.epoch, lg.train_ce, label=lab)
    axes[1].plot(lg.epoch, lg["val_loss"] if "val_loss" in lg and lg.val_loss.notna().any() else lg.dev_loss, label=lab)
axes[0].set_title("training cross-entropy"); axes[1].set_title("validation loss (CE; dev loss if selection = dev)")
for a in axes:
    a.set_xlabel("epoch")
if shown:
    axes[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT_CMP, "training_curves.png"), dpi=150); plt.show()
'''))
    c.append(md("""
## Step 8 – Error analysis of the best neural run
Takes the run with the highest mean of the three official scores, counts what kind of mistakes it makes on reversible pairs, and lists real
examples (texts joined from the dev participant file).
"""))
    c.append(code('''
neural = per_seed[per_seed.model.isin(["bert", "deberta"])].copy()
if len(neural):
    neural["mean3"] = neural[["weighted_f1", "soft_cons", "hard_cons"]].mean(axis=1)
    b = neural.sort_values("mean3", ascending=False).iloc[0]
    print("best neural run:", b.model, b.experiment, "seed", int(b.seed), "| mean of 3 scores = %.4f" % b.mean3)
    run = next(r for r in runs if (r["model_tag"], r["experiment"], r["seed"]) == (b.model, b.experiment, b.seed))
    pred = pd.read_csv(os.path.join(run["run_dir"], "dev_predictions.csv"), dtype=str, keep_default_na=False)
    ref = pd.read_csv(REF, dtype=str, keep_default_na=False)[["instance_id", "reverse_pair_id", "label"]]
    txt = dico_data.load_participant(DATA["dev_participant"])[["instance_id", "text1", "text2"]]
    m = ref.merge(pred, on="instance_id", suffixes=("_gold", "_pred")).merge(txt, on="instance_id")
    rev = m[m.reverse_pair_id != ""]
    wrong = rev[rev.label_gold != rev.label_pred]
    kinds = {
        "predicted NEGATIVE_OTHER on a reversible pair": int((wrong.label_pred == "NEGATIVE_OTHER").sum()),
        "FORWARD <-> BACKWARD direction flip": int((wrong.label_gold.isin(["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]) & wrong.label_pred.isin(["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])).sum()),
        "directional label predicted as EQUIVALENCE": int((wrong.label_gold.isin(["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"]) & (wrong.label_pred == "EQUIVALENCE")).sum()),
        "EQUIVALENCE predicted as directional": int(((wrong.label_gold == "EQUIVALENCE") & wrong.label_pred.isin(["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])).sum()),
    }
    print("wrong rows on reversible pairs:", len(wrong), "of", len(rev))
    for k, v in kinds.items():
        print(f"  {v:4d}  {k}")
    pair_err = [e for e in reports[(b.model, b.experiment, b.seed)]["consistency"]["pair_errors"] if e["soft_consistent"] == "false"]
    print(f"\\nSoft-inconsistent pairs (official report keeps at most 50 pair errors): {len(pair_err)} shown")
    t = txt.set_index("instance_id")
    ex = [{"text1": t.loc[e["first_id"], "text1"], "text2": t.loc[e["first_id"], "text2"], "gold": e["first_gold"],
           "pred(text1->text2)": e["first_prediction"], "pred(text2->text1)": e["second_prediction"]} for e in pair_err[:12]]
    display(pd.DataFrame(ex))
    display(wrong.sample(min(15, len(wrong)), random_state=0)[["text1", "text2", "label_gold", "label_pred"]])
else:
    print("NOT RUN: no BERT/DeBERTa results found.")
'''))
    c.append(md("""
## Step 9 – Save all results
Everything is in `outputs/comparison/` as CSV / JSON / PNG. The cell below zips it for download.
Send me `comparison_table.csv`, `per_seed_results.csv`, `consistency_effect.csv` and the plots for the written analysis.
"""))
    c.append(code('''
zip_path = os.path.join("/content" if IN_COLAB else os.path.dirname(OUT_ROOT), "dico_comparison_results.zip")
import zipfile
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(OUT_CMP, "**", "*"), recursive=True):
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, OUT_ROOT))
print("saved", zip_path)
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
'''))
    return notebook(c)


def main():
    os.makedirs(NB_DIR, exist_ok=True)
    nbs = {
        "01_BERT_Training.ipynb": training_notebook(
            "bert-base-uncased", "bert", "BERT", "transformers",
            "Hyper-parameters (same for BERT and DeBERTa so the comparison is controlled): learning rate 2e-5, 8 epochs with early stopping "
            "(patience 3), batches of 16 units (≈27 rows), max length 32 tokens, AdamW with weight decay 0.01 and 10% warm-up, mixed precision. "
            "They are standard small-data fine-tuning values, not tuned."),
        "02_DeBERTa_Training.ipynb": training_notebook(
            "microsoft/deberta-v3-base", "deberta", "DeBERTa-v3-base", "transformers sentencepiece protobuf",
            "Hyper-parameters are identical to the BERT notebook (learning rate 2e-5, 8 epochs, early stopping patience 3, batches of 16 units, "
            "max length 32). If DeBERTa stays at chance level in the first epochs, try `LR = 3e-5` and tell me; do not change it for one model only without rerunning the other."),
        "03_Official_Evaluation_and_Comparison.ipynb": comparison_notebook(),
    }
    for name, nb in nbs.items():
        with open(os.path.join(NB_DIR, name), "w") as f:
            json.dump(nb, f, indent=1)
        print("wrote", name, len(nb["cells"]), "cells")


if __name__ == "__main__":
    main()
