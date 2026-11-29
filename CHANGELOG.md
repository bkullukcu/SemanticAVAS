# Changelog

## Unreleased — consistent scale bounds in final-model tuning

- `_choose_alpha` now clips inner predictions to the declared `scale_bounds` instead of a
  hard-coded 0–100 range, so the final model's alpha is chosen under the same rule as the
  reported held-out evaluation and `predict`. Default (0–100) behaviour is unchanged.

## 0.9.0 — WAV-to-semantic prediction

- Added a trained WAV predictor with a portable NumPy model archive and CLI commands.
- Added nested sound- or family-held-out evaluation and a training-mean comparison.
- Added rating-table joins, repeated-listener aggregation, acoustic feature provenance and feature-range diagnostics.
- Added an end-to-end generated-audio tutorial and predictive-model regression tests.

## Unreleased — README figures and documentation

- Added plots of participant-balanced synthetic rating profiles and catalogue target ranking.
- Added a standalone figure regeneration script, a short FAQ and figure validation tests.
- Kept the existing CI dependencies and semantic ranking implementation.


## 0.8.2 — release candidate

- Standardized CSV and NumPy input conversion with explicit schemas.
- Added validation of input units, identifiers and output provenance.
- Prepared a standalone repository with installation examples and tests.

Earlier development revisions were maintained privately; this is the first proposed GitHub release.
