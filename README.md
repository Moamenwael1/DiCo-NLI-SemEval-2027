# DiCo-NLI | SemEval-2027 Task 2 — English Track 1

University NLP project, Fall 2026. Four-class phrase-pair inference using classical and
neural baselines, directional-consistency training, prompt engineering and probability voting.

**Team:** ` WUBBA-02-24-03403 `  
**Status (18 December 2026):** Development experiments, four-model checkpoint replay and
Codabench development submission completed. The submitted English Track 1 results match the
local replay scores. The final evaluation test set has not been evaluated.

## Team contributions

| Team member | Confirmed implementation and experiment responsibilities |
|---|---|
| Aley eldin osama Ali Ali | DeBERTa and ELECTRA |
| Moamen Wael Mohammed | FLAN-T5 and ensemble learning |
| Ziad Magdy | BERT, baseline and ALBERT |
| Seif Eldeen Nasser | ModernBERT |

See [contribution statement](docs/contributions.md) for the individual contribution record.

## Codabench development submission

| Field | Value |
|---|---|
| Team |  WUBBA-02-24-03403  |
| Track | Track 1 — English |
| Submission ID | 1119143 |
| Submission date | 16 December 2026 |
| Status | Finished |
| Weighted F1 | 0.840064 (84.01%) |
| SoftCons | 0.866426 (86.64%) |
| HardCons | 0.826715 (82.67%) |

The values above were displayed on the development leaderboard and match the verified local
ensemble. Development labels are public; this is not a final test result or an official ranking.

![Codabench development leaderboard row (cropped evidence)](docs/codabench_development.webp)


## Results on the official English development set

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| Team helper TF-IDF + LR baseline (separate run) | 61.23% | 80.51% | 64.62% |
| ELECTRA CE seed42 | 53.11% | 64.26% | 54.87% |
| ModernBERT baseline (fresh evaluation) | 70.99% | 77.62% | 70.04% |
| ModernBERT optimized (fresh evaluation) | 78.65% | 81.23% | 75.81% |
| FLAN-T5 V2 standard seed42 | 69.29% | 71.48% | 65.70% |
| FLAN-T5 V2 prompt seed42 | 75.06% | 77.62% | 71.48% |
| DeBERTa CE seed42 | 82.03% | 85.92% | 81.23% |
| DeBERTa consistency seed44 (best single by F1) | 82.49% | 87.36% | 82.31% |
| **Final verified seed42 ensemble** | **84.01%** | **86.64%** | **82.67%** |
| Exploratory eight-checkpoint ensemble | 84.52% | 88.81% | 84.12% |

Full scores: `results/ensemble/individual_scores.csv`, `ensemble_scores.csv`, `ablation.csv`.
The exploratory result is a dev-selected candidate; all of its weights were not verified available.
The final candidate uses DeBERTa CE (1/6), DeBERTa consistency (1/6), ModernBERT optimized (1/3)
and T5 V2 prompt (1/3), all seed42. These results are **not held-out test estimates**.
No single official composite ranking metric has been defined in the task rules provided by the team.
The older Unified notebook contains historical results and a different TF-IDF/BERT implementation;
do not conflate its comparison table with the fresh scores above. The supplied helper baseline is
a team baseline, not verified as the organizers' baseline.

## 1. Data and model files

Official task: https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/
Official code/data: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI
ModernBERT teammate project: https://github.com/sayfeldinn/semeval-2027-dico-nli
The teammate report imports its own `src.common` and `src.train` and expects its original
processed data, figures and results. Those source files were not uploaded in this package;
use that repository and follow its instructions to reproduce training. The Drive add-on loads
the teammate's published checkpoints instead:
- https://huggingface.co/sayfeldinn/modernbert-base-dico-nli-baseline
- https://huggingface.co/sayfeldinn/modernbert-base-dico-nli-optimized

English participant data: 3,042 training rows, 660 development rows. Labels:
EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER.
Obtain the official train/dev files from the task repo, extracting its official train/dev archives
if needed. No source PhrasIS data or hidden test labels are required or included.

Model weights, checkpoints, data and supporting artifacts are stored separately in the team
[Google Drive project folder](https://drive.google.com/drive/folders/1rWJ-BXHxBUaEzJNKqqq7-5hPD0flk2CV?usp=sharing).
Use the folder with authorized access; model weights are not included in this repository.
The folder includes project artifacts needed for Colab replay; use the saved T5 rescue ZIP if necessary.
Do not publish large model weights, restricted data, private credentials, or the dataset without
checking permission. Use a private repository until code/data licensing and access are confirmed.

Expected Colab path (change the notebook root if copying elsewhere):
```
/content/drive/MyDrive/DiCo_NLI_Final_Project/
  data/train/dico_nli_train_track1_participant_labeled.csv
  data/dev/dico_nli_dev_track1_participant_labeled.csv
  data/dev/dico_nli_dev_track1_reference.csv
  evaluation_functions/
  dico_nli_colab.zip
  models/deberta_ce/
  models/deberta_consistency/
  models/modernbert_optimized/
  models/flan_t5_prompt_v2/
  results/<model>/<variant>/seed42/dev_probabilities.csv
```
Each model folder must contain config, weights and tokenizer files. The optional T5 recovery cell
expects the previously saved `FLAN_T5_Prompt_Rescued.zip` if the Drive model directory is absent.
The final notebook checks the known T5 tensor hash. The model files were not inspected here.

## 2. Quick verification (no GPU, no training)

Extract this repository. Python 3.10+ sufficient for the CPU-only archival check:
```bash
python scripts/verify_saved_results.py
```
This recomputes weighted F1 using the saved development gold labels, verifies all 17 archived
probability files and compares final labels, not neural-model inference. For independent official
scoring including SoftCons and HardCons, supply the official dev reference:
```bash
python scripts/verify_saved_results.py --reference /path/to/dico_nli_dev_track1_reference.csv
```
The official scorer is included as provided. The above reference file was not uploaded into the
packaging workspace, so only the no-reference check was executed here. With it, the command checks
all three metrics for 17 individual runs plus the final ensemble.

To score a single predictions file with the official scorer:
```bash
python -m evaluation_functions --gold /path/to/dico_nli_dev_track1_reference.csv --predictions results/final_inference/dev_predictions.csv --output-dir replay_outputs
```

## 3. Replay the final model inference in Colab (recommended for the demo)

1. Choose a GPU runtime. Mount Google Drive. If access is via a shared folder, create a My Drive
   shortcut or update the root variable to your actual path.
2. Upload/extract this project ZIP into /content. If a Drive results file or scorer is missing,
   execute from the extracted repository directory:
   ```bash
   python scripts/restore_drive_results.py /content/drive/MyDrive/DiCo_NLI_Final_Project
   ```
   This copies only missing probability/prediction/scoring files and helpers; it never overwrites.
3. Open `notebooks/06_Final_Inference.ipynb`. Install its pinned Transformers 4.57.6 dependencies
   in a fresh runtime; restart session if packages were previously loaded. Run setup, optional
   T5 recovery (only if missing), model checks, scoring definitions and the tokenizer patch, then
   the final DEV replay verification. Intermediate single-model debug cells may be skipped.
4. The expected scores match the table above; 660 ensemble labels and every component's labels
   matched the supplied previous run. There were small differences in floating-point probabilities:
   max 0.00562846 (DeBERTa CE), 0.00471705 (DeBERTa consistency), 0.00001210 (ModernBERT),
   0.00000003 (T5), 0.00129495 (ensemble). The original 0.001 tolerance did not pass for both DeBERTa
   models or the ensemble. Prediction/official-score replay passed, **not exact probability replay**.
5. Run backup cell if needed. Keep `TEST_PATH=None` until official unlabeled test data is available.
   Test inference has not been run. The renamed optional output is track1_predictions.csv.
6. The full package is not one Run-All notebook. Use separate fresh runtimes for training variants
   where dependency versions differ. For precise environment evidence, see
   `resources/colab_environment_snapshot.txt` (full 721-line freeze) and individual notebook setup.
   `requirements.txt` is a smaller final-environment dependency list; install a PyTorch build
   appropriate to your CUDA hardware/CPU, preferably using the existing Colab build. Its full
   install was not tested here. Do not treat the final freeze as proof of historical training versions.

## 4. Training and experiment reproduction (only if needed)

The original Colab notebooks and results are preserved. Use a new separate Drive project folder
if retraining so you do not overwrite verified artifacts. See each notebook's actual hyperparameters.
- `01_Unified_Training.ipynb`: run shared data setup, then relevant model sections. Use
  `resources/dico_nli_colab.zip` when the helper setup asks for it (place in /content or the
  configured Drive folder). Run TF-IDF+LR and BERT separately. For DeBERTa and ALBERT select
  seeds 42,43,44; CE lambda=0 vs consistency lambda=1; max length 32, 8 epochs max, batch
  16 units, LR 2e-5, weight decay .01, warmup .1, patience 3, grouped internal validation.
  The helper stores first-seed checkpoint only by default. Training batches use reversal groups
  from training data, not dev/test inference. The old T5 sections are superseded by V2 and should
  not be run for the current ensemble. Historical results are not the canonical table.
- `02_ELECTRA_Original.ipynb` and `02b_ELECTRA_Drive.ipynb`: seed42, Google ELECTRA base
  discriminator, 3 epochs, max length 128, LR 2e-5, batch 4 with accumulation 4. The Drive version
  loads a completed model or trains/resumes when absent. Selection uses dev weighted F1, so
  its dev score is a selection result. Run the recovery-only cell only if an interrupted save
  needs it; avoid rewriting trainer state on a normal loaded model.
- `03_ModernBERT_Original_Report.ipynb`: teammate historical HPO report, not a standalone trainer.
  Use external teammate repo above for its training scripts; `03b_ModernBERT_Drive.ipynb`
  imports and scores the two published checkpoints; run cells through the ModernBERT comparison
  and skip the later unrelated troubleshooting.
- `04_FLAN_T5_V2.ipynb`: set EXPERIMENT to standard or prompt explicitly; use separate output folders.
  FLAN-T5 base, seed42, 2,744 training/298 grouped internal validation rows, 5 epochs, LR 2e-5,
  batch 4, accumulation 2, max input 128 standard /256 prompt, targets equivalent/forward/backward/other.
  Candidate-label conditional log probabilities are normalized at inference. V2 uses distinct checkpoint
  hashes; the superseded collapsed duplicate T5 checkpoints are not used. If verification markers
  point to missing files, do not blindly resume or delete anything; restore the matching backup.
- `05_Ensemble_Learning.ipynb`: CPU-only; requires all 17 saved probability files and the dev
  reference. Run after the files have been restored. Weights and candidate selection are from
  the development split; no pair links or row IDs are predictive features.

## 5. Submission and analysis

`submission/track1_development_submission.zip` is the final verified dev prediction file in the
required format with exactly 660 rows, root member track1_predictions.csv, two columns.
The team successfully submitted this ZIP to the Development phase (submission 1119143).
Do not upload the entire repository ZIP to Codabench. In final evaluation, package the official test
predictions and a plain-text description.txt (team/contact, system, models/data, independent prediction)
at archive root, no extra files. Do not submit dev IDs to the final phase.

`docs/error_analysis.md` and `results/final_inference/error_confusion_counts.csv` summarize the final
prediction errors. For qualitative examples, supply the official labeled dev participant CSV:
```bash
python scripts/export_error_examples.py --dev /path/to/dico_nli_dev_track1_participant_labeled.csv --out replay_outputs/dev_examples.csv
```
Create replay_outputs first. Review examples on dev only. Never manually inspect or label the test set.

## 6. Credits, disclosure and completion

External sources: official DiCo-NLI organizers/scorer; BERT, DeBERTa-v3, ALBERT, ELECTRA,
ModernBERT and FLAN-T5 pretrained model authors; Hugging Face Transformers, PyTorch,
scikit-learn and other packages listed in requirements. Cite the task and model papers in the report.
AI assistance: Claude was disclosed in the original helper README; ChatGPT assisted notebook
organization, debugging, verification scripts and documentation. The authors must verify the
full declaration and take responsibility for the work. Original helper README in resources is
historical, not current project status.

**Before course submission:** complete the individual analysis and paper-writing responsibilities in
`docs/contributions.md`, confirm instructor access to the linked Drive folder and submit the scientific paper
and slides. The team should provide registration evidence and a full leaderboard screenshot to the
instructor if required; the cropped leaderboard row above records the confirmed development result.
Student IDs should be provided privately to the instructor rather than posted in this public repository.
