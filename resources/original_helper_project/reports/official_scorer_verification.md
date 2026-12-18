# Official scorer verification

Source inspected: the `evaluation_functions/` package supplied by the team (files: `labels.py`, `io.py`, `validation.py`,
`metrics.py`, `scorer.py`, `cli.py`, `schemas.py`). It is copied unchanged into this project. Every reported
Weighted F1 / SoftCons / HardCons comes from this package (in-process `score_files`, or the CLI
`python3 -m evaluation_functions --gold ... --predictions ... --output-dir ...`). No metric is re-implemented.

## Rules read from the source (not guessed)

| Topic | What the code does | Where |
|---|---|---|
| Labels | `EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER` (this order) | `labels.py` |
| Reversal | EQ->EQ, FORWARD<->BACKWARD. `reverse_label("NEGATIVE_OTHER")` raises: no reverse exists | `labels.py` |
| Weighted F1 | per-label F1 over all 4 labels, weighted by gold support; zero-division gives 0 | `metrics.compute_classification_report` |
| Rows in SoftCons / HardCons | only unique reciprocal pairs built from rows that have a `reverse_pair_id` (= gold-reversible rows). NEGATIVE_OTHER gold rows (empty `reverse_pair_id`) are excluded. Dev: 277 pairs | `validation.build_reversible_pairs` |
| SoftCons (per pair) | `first_pred in {EQ,FWD,BWD}` **and** `second_pred == reverse_label(first_pred)`. Gold is ignored | `metrics.compute_consistency_report` |
| NEGATIVE_OTHER predicted on a reversible pair | **never soft-consistent** (first prediction must be reversible; a NEG second prediction cannot equal a reverse label). Also counts as an error for HardCons | same |
| HardCons (per pair) | `first_pred == first_gold` and `second_pred == second_gold` | same |
| Scores are fractions of pairs | `count / number_of_reversible_pairs` | same |
| Reference validation | reciprocal `reverse_pair_id`, same `pair_id`, compatible reverse labels, reversible label only; no whitespace in ids | `validation.validate_reference_records` |
| Prediction validation | columns exactly `instance_id,label`; valid labels; no duplicates, no missing, no unknown ids | `io.py`, `validation.py` |

Consequence for this project: the Stage-1 re-implementation counted (NEG, NEG) as consistent and gave the TF-IDF baseline
SoftCons 0.895; the official code gives **0.805**. All earlier custom numbers are superseded.

## Checks that were executed (CPU, `tests/test_logic.py`, all pass)

* Gold labels used as predictions through the official **CLI** give Weighted F1 = SoftCons = HardCons = 1.0.
* Five hand-built cases confirm the rules above, including `(NEG, NEG)` on a reversible pair -> SoftCons 0, HardCons 0, and
  an extra NEGATIVE_OTHER row being excluded from both consistency scores.
* The shipped baseline prediction file has the exact `instance_id,label` format and template order; its official scores
  are Weighted F1 0.6123, SoftCons 0.8051, HardCons 0.6462.
* Reverse partners derived from `pair_id` in the *participant* file are identical to the official `reverse_pair_id`
  for all 660 dev rows, and the derived table passes the official reference validation.

## Not verified
* The scorer shipped by the organizers may be updated before the evaluation phase (README: scoring may change for the final
  phase). Re-check against the repository version before final submission.
* The leaderboard (CodaBench, competition 18038) itself: not accessed; no registration or submission has been made.
