# Packaging and limitations

- Renamed notebooks for ordering; original name mapping retained in resources.
- Fixed malformed indentation and replaced unsupported training-argument JSON serialization in ELECTRA Drive notebook cell 4. Its historical recovery cell remains marked as recovery-only.
- Accepted canonical and p_-prefixed probability columns in ensemble validation; no changes to voting.
- Renamed optional test inference predictions file to track1_predictions.csv; final ZIP still requires a genuine description.txt.
- Saved authentic archived model/ensemble results; historical helper archive and reports retained for provenance. No models retrained or rescored from weights in this workspace.
- Created CPU artifact check, missing-file Drive restoration, and dev-only error-example export.
- ModernBERT teammate training code is not contained in the original report notebook; external repository needed. If the original code differs from the public repository, the team must include its exact source and revision.
- Final inference expects an accessible Drive folder and optional rescued T5 model; access not tested here.
- Official scorer consistency metrics checked only against supplied reports here, not recomputed without official reference; no claim of independent full end-to-end GPU reproduction.
- Paper, presentation, names/contributions, official registration and leaderboard evidence not supplied.
