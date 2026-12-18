# Stage 1 – Data audit (DiCo-NLI Track 1, English)
Raw audit output: reports/data_audit_raw.txt (script: src/audit_data.py). Baselines: reports/stage1_baselines.json.

## Files
Train: 3,042 rows; dev: 660 rows; each with reference / participant_labeled / submission_template CSVs. No test file (expected).
Reference and participant files are identical except reference has `reverse_pair_id`. Templates: `instance_id,label`, label empty, same ids and order.

## Findings
- No missing values except `reverse_pair_id` blank on NEGATIVE_OTHER rows (478 train, 106 dev) – by design, these have no partner.
- Labels (train/dev): FORWARD 881/190, BACKWARD 881/190, EQUIVALENCE 802/174, NEGATIVE_OTHER 478/106. Language en-en only. Texts are very short (mean 3 words, max 15).
- Pair integrity: every reverse_pair_id exists, is symmetric, has swapped text1/text2, same pair_id. 0 violations. Partners always in the same split.
- Verified reversal mapping (observed in data, 100%): FORWARD<->BACKWARD, EQUIVALENCE<->EQUIVALENCE. Matches README. NEGATIVE_OTHER: no reverse in data, README silent; excluded from SoftCons/HardCons.
- Leakage: 0 shared pair_id / instance_id between train and dev. 7 dev rows (1%) have an exact (text1,text2) match in train, all with the same label (near-duplicate content, not a split bug). 63 dev rows have both strings seen in train.
- Duplicates: 94 train rows share (text1,text2) with another row; ONE conflict: "South Africans" -> "South Africa" is FORWARD_ENTAILMENT (pair 65) and NEGATIVE_OTHER (pair 2985). Label noise, left as is.

## Consequences for the research plan
1. Train already contains BOTH directions of every reversible pair. Reverse augmentation therefore adds nothing for FORWARD/BACKWARD/EQUIVALENCE; it only matters for NEGATIVE_OTHER, whose reversal is unspecified. Do not invent Rev(NEG)=NEG as truth; test it as an explicit ablation, and otherwise realise "directional" gains via consistency loss and pair-aware batching.
2. Any validation split from train must group by pair_id (otherwise partners leak).
3. Dev's balanced-ish classes: NEGATIVE_OTHER (16%) and EQUIVALENCE are the hard classes.

## Verified so far (local scorer src/scoring.py – a re-implementation, NOT the official one)
| model | W-F1 | SoftCons | HardCons |
| majority | 0.129 | 0.000 | 0.000 |
| random (seed 42) | 0.275 | 0.231 | 0.065 |
| TF-IDF+LR (order-aware) | 0.612 | 0.895 | 0.646 |
Organizers' pilot DeBERTa-v3-base (different split: "positive combined track"): 0.75 / 0.84 / 0.79 – not directly comparable.

## Problems / limits
- Official scorer (evaluation_functions/) could not be fetched (robots-blocked) and the official README doesn't define Rev(NEGATIVE_OTHER) for the SoftCons prediction check; local numbers must be re-checked with the official scorer.
- This sandbox: 2 CPU, 7 GB RAM, no GPU, no torch/transformers, no pip/network. BERT/DeBERTa cannot be run here.
- Registration: not done. Needs your team.
