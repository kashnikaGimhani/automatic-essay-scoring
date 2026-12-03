Pairwise trait similarity (correct rubric only; test-only).
by_essay: one row per essay/run/k/trait pair.
by_score_level: matched NUMERIC score levels only; different ranges may have no overlap.
by_run: essay averages within a run.
by_k: MEAN and sample SD across runs (runs weighted equally).
matrices: symmetric trait-pair averages for each k.
rubric/evidence cosine_mean_level is NaN with no common score levels.
weighted rubric/evidence and final feature cosine compare trait-level aggregate features.
Attention-token cosine is based on essay-only tokens and averaged heads/weighted levels.
High cosine similarity alone does not prove the model ignores trait differences.
