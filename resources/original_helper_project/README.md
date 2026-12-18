# DiCo-NLI (SemEval-2027 Task 2) – Track 1 English: Colab workflow

Everything needed to run BERT / DeBERTa experiments (with and without a consistency-aware loss) on Google Colab and to compare them with the
**official scorer**. **Status: notebooks prepared and statically checked; NO neural model has been trained yet.** The only executed experiment is the
TF-IDF + Logistic Regression baseline (see "Tested / not tested").

## Contents
```
dico_nli_colab/
  notebooks/01_BERT_Training.ipynb  02_DeBERTa_Training.ipynb  03_Official_Evaluation_and_Comparison.ipynb
  src/            dico_data.py (data, pairs, leakage checks)  dico_train.py (training + consistency loss, needs torch)
                  dico_scoring.py (wrappers around the official scorer)  dico_utils.py (zip/collect helpers)
  evaluation_functions/   official scorer, unchanged
  baseline/       baseline_tfidf.py, dev_tfidf_lr.csv (dev predictions), tfidf_summary.json
  reports/        experiment_plan.md, official_scorer_verification.md, stage1_data_audit.md
  tests/test_logic.py     CPU tests (no torch)      tools/  build_notebooks.py, verify_notebooks.py
  requirements.txt  README.md
```

## Run it on Google Colab (step by step)
1. Put `dico_nli_colab.zip` (this project) and `DATA_NLP_Project.zip` (the data) somewhere you can reach: your computer, or one Google Drive folder (e.g. `MyDrive/dico_nli`).
2. Open `notebooks/01_BERT_Training.ipynb` in Colab (File ▸ Upload notebook). Runtime ▸ Change runtime type ▸ **T4 GPU**.
3. Run the cells one by one. In Step 4 a file dialog asks for the two ZIPs (or set `SOURCE = "drive"` and `DRIVE_FOLDER`).
4. First pass with `SMOKE_TEST = True` (default): about 1 epoch on ~100 units, checks the whole chain in minutes. Its numbers mean nothing.
5. Set `SMOKE_TEST = False` in Step 2, run Steps 2–9: 2 experiments (`ce`, `cons_lam1`) × 3 seeds (use `SEEDS = [42]` for a quick pass). The last cell downloads `dico_outputs_bert.zip` – keep it.
6. Repeat with `02_DeBERTa_Training.ipynb` → `dico_outputs_deberta.zip`.
7. Open `03_Official_Evaluation_and_Comparison.ipynb` (CPU is fine), provide the two project/data ZIPs and both outputs ZIPs (upload, or Drive folder, or same session). It re-scores everything with the official scorer and writes the comparison table, plots, per-class metrics, confusion matrices and error analysis to `outputs/comparison/` (downloaded as `dico_comparison_results.zip`).
8. Send me the outputs / comparison ZIP for analysis.

If Colab disconnects: reopen the notebook, rerun from Step 1; restore earlier results by uploading `dico_outputs_*.zip` (finished runs are skipped).

## Run the CPU parts locally (Python ≥ 3.10)
```bash
pip install -r requirements.txt            # numpy pandas scikit-learn scipy matplotlib (torch/transformers only needed for training)
export DICO_DATA_DIR=/path/to/folder/with/the/csv/files
python tests/test_logic.py --data-dir "$DICO_DATA_DIR"
python baseline/baseline_tfidf.py --data-dir "$DICO_DATA_DIR"
python tools/verify_notebooks.py --data-dir "$DICO_DATA_DIR"
python3 -m evaluation_functions --gold "<dev reference csv>" --predictions baseline/dev_tfidf_lr.csv --output-dir /tmp/scores   # official command
```
The notebooks also run locally from the `notebooks/` folder (set `DICO_DATA_DIR`); training needs a GPU.

## Outputs per run: `outputs/<model>/<experiment>/seed<N>/`
`log.csv` (per-epoch train/val/dev losses and official scores), `dev_predictions.csv` (official `instance_id,label`), `dev_probabilities.csv`, `scores.json`/`scores.txt` (official scorer), `summary.json` (config, seed, best epoch, training time, versions), optional `model/` (first seed only).

## Rules followed
Train only on `*_participant_labeled.csv`; dev `reference.csv` only for official scoring; no test data; no PhrasIS; no reverse label invented for NEGATIVE_OTHER; internal validation split grouped by `pair_id`. Details: `reports/experiment_plan.md`, `reports/official_scorer_verification.md`.

## Tested / not tested
| Item | Status |
|---|---|
| Data loading, pair derivation (equals official `reverse_pair_id` on dev), grouped split, leakage report | Tested on the real data (CPU) |
| Official scorer: source read, CLI run, hand-built rule cases, baseline predictions | Tested (CPU) |
| TF-IDF + LogReg baseline | Executed: dev Weighted F1 0.6123, SoftCons 0.8051, HardCons 0.6462 |
| Notebooks: valid JSON, every code cell compiles, no undefined names, same labels/paths | Checked |
| Notebooks 01/02 setup + data-audit cells | Executed with a stub in place of torch |
| Notebook 03 | Executed end-to-end on **synthetic** run folders in a throw-away copy (code path only; no real results exist) |
| `src/dico_train.py`, notebook 01/02 training/GPU cells, model downloads, Colab upload/Drive/download cells | **Not executed** (no torch, GPU, Colab or network here). Independently reviewed by reading only |
| BERT / DeBERTa results, consistency-loss effect | **None yet** |
| CodaBench registration / leaderboard | **Not done** (needs your team account) |

## AI-assistance declaration
Code, notebooks and reports in this folder were written with the help of an AI assistant (Claude). The team is responsible for understanding and being able to explain all of it; a table of individual contributions still has to be added by the team.
