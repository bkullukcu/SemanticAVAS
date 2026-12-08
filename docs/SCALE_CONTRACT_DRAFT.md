# Scale contract consolidation (draft)

Consolidates #14 and #18. Explicit ScaleSpec bounds/direction retain raw ratings;
direction only changes values on explicit oriented normalization. Numeric target
distance is direction-invariant when targets and ratings are in the same units.
Legacy 0–100 defaults remain for callers without declarations; SemanticAtlas
keeps accepting historical unbounded input when no explicit scale_specs is passed.
Explicit specs validate inputs and targets, and provide widths for ranking and
both bootstraps. WAV nested and final-fit tuning use clipped, width-normalized
MAE; final sound-level inner folds now match the four-fold outer procedure.
Reported MAE stays in raw points for compatibility; mixed-scale aggregate raw
MAE is not comparable across scales. Do not claim new empirical performance.
The common fit/tuning engine, experimental #15–#17 integration, CLI/model
persistence of full polarity metadata and migration of all old examples remain
follow-up work. #14/#18 remain open until this candidate passes CI and review.

AI-assisted (ChatGPT), incorporating Claude's lower-bound fixture from #18.
