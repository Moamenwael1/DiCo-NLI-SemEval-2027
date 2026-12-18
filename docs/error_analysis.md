# Final seed42 ensemble — development error analysis

Derived from the supplied archived development gold labels and the final replay prediction CSV.
660 instances, 554 correct, 106 incorrect (accuracy 83.94%, weighted F1 84.01%).
The earlier exploratory confusion matrix in results/ensemble belongs to a different candidate.

Most frequent mistakes (gold → predicted):
- EQUIVALENCE → NEGATIVE_OTHER: 22.
- FORWARD_ENTAILMENT → NEGATIVE_OTHER: 11.
- NEGATIVE_OTHER → BACKWARD_ENTAILMENT: 11.
- EQUIVALENCE → BACKWARD_ENTAILMENT: 10.
- NEGATIVE_OTHER → FORWARD_ENTAILMENT: 10.
- NEGATIVE_OTHER → EQUIVALENCE: 10.

The model struggles most with distinguishing equivalence from non-entailment and with whether
a negative pair supports a directional relationship. Direct forward/backward swaps occurred
only twice in each direction; this does not imply perfect pairwise consistency.

The verified ensemble soft consistency was 86.64%, and hard consistency 82.67%;
these are archived official metrics, not a new test result. Weight selection used development
scores, so held-out performance remains unknown. The ablation.csv file describes the all-seed
family-balanced exploratory reference (82.93% F1), not the four-checkpoint final candidate.

Full counts and error identifiers are in results/final_inference.
Qualitative error examples require the official labeled development text CSV, not included here.
Use scripts/export_error_examples.py with the official development file, then verify example-level
interpretations before including them in the paper. No examples or causal explanations are fabricated.
