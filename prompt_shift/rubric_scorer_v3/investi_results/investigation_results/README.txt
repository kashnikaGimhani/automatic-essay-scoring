TEST-ONLY AES rubric investigation

prediction_details.csv: per-run per-essay per-trait correct and swapped score, gold, signed/absolute error.
prediction_errors_by_run_trait.csv: error severity and QWK per condition/trait/run.
prediction_errors_by_k_trait.csv: arithmetic mean and sample SD of per-run statistics; repeated essays are not treated as independent runs.
representation_similarity_by_essay.csv: level-wise cosine and pooled evidence/trait-feature cosine, plus prediction changes.
representation_similarity_by_k_trait.csv: descriptive averages over essay-run pairs.
attention_html/: attention visualization for both rubric conditions for each trait (selected essays/runs).
attention is NOT a causal explanation and level_weights are NOT class probabilities.
Only matched score-label positions are compared. No optimizer or backward pass is invoked.
