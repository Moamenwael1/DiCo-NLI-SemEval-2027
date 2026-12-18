# Experiment plan (Track 1 – English)

Status legend: **Implemented, not executed** (needs your GPU run) · **Executed** (real result exists).

| # | Experiment | Where | Status |
|---|---|---|---|
| 1 | TF-IDF + Logistic Regression baseline | `baseline/baseline_tfidf.py` | **Executed**: dev Weighted F1 0.6123, SoftCons 0.8051, HardCons 0.6462 (official scorer) |
| 2 | BERT, cross-entropy (`ce`) | notebook 01 | Implemented, not executed |
| 3 | DeBERTa-v3-base, cross-entropy (`ce`) | notebook 02 | Implemented, not executed |
| 4 | BERT + consistency loss (`cons_lam1`) | notebook 01 | Implemented, not executed |
| 5 | DeBERTa-v3-base + consistency loss (`cons_lam1`) | notebook 02 | Implemented, not executed |

Notebook 03 compares everything with the official scorer; experiments without saved results are shown as NOT RUN.

## Why each experiment
1. Cheap reference point; shows how far surface word overlap goes (the organizers' pilot reports DeBERTa-v3-base around 0.75 / 0.84 / 0.79 on a different split, so it is not directly comparable).
2./3. Pre-trained encoders read both phrases together as a sentence pair; these are the plain fine-tuning baselines.
4./5. Same models and settings, only the loss changes, so any change in Weighted F1, SoftCons or HardCons is attributable to the consistency term. Each metric is reported separately.

## Controlled design
* Same data, same pair-aware batches (a batch holds whole pairs), same seeds (default 42, 43, 44), same hyper-parameters, same epoch-selection rule for every run.
* `ce` is the `lam = 0` run of the same code path. `lam` is configurable (`LAMBDAS` in the notebook); a sweep such as `[0, 0.5, 1, 2]` is one edit.
* Hyper-parameters (not tuned): lr 2e-5, 8 epochs, early stopping patience 3, 16 units per batch (~27 rows), max length 32 tokens, AdamW weight decay 0.01, 10% linear warm-up, gradient clipping 1.0, mixed precision.

## Data rules followed
* Train on `dico_nli_train_track1_participant_labeled.csv` only. The dev `reference.csv` is used only by the official scorer; no train `reference.csv` is read; `load_participant` rejects any file with a `reverse_pair_id` column.
* Pair partners for the consistency loss come from `pair_id` groups of the participant file (checked equal to the official `reverse_pair_id` on dev).
* Epoch selection default: `internal_val` = 10% of training pair_ids held out (both directions together), so the official dev set is only used for final local evaluation. `SELECTION = "dev"` is available (recorded in `summary.json` as `dev_used_for_selection`; dev scores are then optimistic). Per-epoch dev metrics are logged for curves but are not used for selection or gradients in `internal_val` mode.
* No test data, no PhrasIS, no NEGATIVE_OTHER reverse augmentation, no invented reverse label.
* Known data issues kept as they are: 94 train rows share a text pair with another train row; one text pair ("South Africans" -> "South Africa") has conflicting labels; 7 dev rows have an exact text pair in train (same label).

## Consistency loss
See notebook step 6 and the docstring of `src/dico_train.py`. `L = CE + lam * CONS`, where CONS is the symmetric KL between P(x) and Rev(P(x_rev)) over the 3 reversible labels, averaged over gold-reversible pairs in the batch. NEGATIVE_OTHER is not part of CONS. Kept only if the executed results support it.

## After you run the notebooks
Send `dico_outputs_bert.zip`, `dico_outputs_deberta.zip` and the files listed at the end of notebook 03. Next experiments to consider depend on the results (λ sweep, class weights, more seeds, training on train+dev for the final submission).
