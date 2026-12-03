# Model B: single-trait rubric-level relationship matching

This is a new architecture. **Old E1/E2 checkpoints are incompatible.**

## Files
- `base_aes.py`: source-train using the unchanged prompt split and five seeds; optionally zero-shot test.
- `lora_adaptor.py`: unchanged crossed 25+5 few-shot schedule, LoRA encoder adaptation, per-run CSV and QWK aggregates.
- `protocol.py`: copied without changes from supplied `protocol(3).py`.
- `run_base_aes_2.sh`, `run_lora_adaptor_2.sh`: SLURM examples, executed from the same project root as the original launchers.

The project's existing `utils.py`, essay TSV, prompt metadata JSON, and target split directories are still required. They were not included in the upload. Launch with `sbatch model_b_relationship/run_base_aes_2.sh`, then `sbatch model_b_relationship/run_lora_adaptor_2.sh` from project root. The launchers' working directory remains the same as in the user's original files.

## Key changes
- Base RoBERTa mean-pool regression head is retained as an auxiliary score predictor and a Gaussian level prior.
- Per-level descriptor-token queries attend to essay tokens using shared cross-attention.
- Attention pooling over rubric query outputs creates a different evidence representation per score level.
- A shared MLP head scores each essay–descriptor compatibility, using evidence, rubric, product, and absolute difference features.
- Cross-entropy over all valid levels explicitly trains true-level relationships to outrank alternatives.
- Final score uses posterior-weighted score expectation, combining a Gaussian regression prior and gated rubric logits.
- Train loss = 1.0 x final MSE + 0.25 x base MSE + 1.0 x level cross-entropy; coefficients configurable.
- No criterion-specific adapter (that's Model C). No extra prototype or contrastive loss.
- Prompts with missing selected-trait labels are label-masked; for any *labeled* prompt, require at least two descriptor levels and a descriptor exactly matching each observed label. No fabricated rubric fallback.
- Saves base predictions, rubric matching logits, posterior probabilities, level identities, final predictions and gate to output CSV.

## Experiment protocol held fixed
Source: all prompts except heldout Prompt 2, split by prompt with dev ratio 0.1, five base seeds 12/22/32/42/52. Targets: `target_splits_v3/heldout_2/test.tsv` with each seed's `fewshot_{k}.tsv` and `dev_{k}.tsv`. LoRA: 25 crossed seed combinations + 5 repeat diagonal runs, k = 8/16/32/64; five base checkpoints required. Trait `organization`, as original scripts.

## Caveats
- The refiner is learned **jointly** during base training; it is not an independently pre-trained frozen essay-only checkpoint. For apples-to-apples comparison, compare against the original essay-only model using the same data and seed setup.
- Final scoring uses the expected score of candidate levels; it is not always equal to the highest-probability level.
- `prior_sigma=0.18` is specified in **normalized 0–1 score units**, and is a hyperparameter rather than calibrated uncertainty.
- Score-level rubric text must actually exist in the `cross_attention_score_texts` bank (fallback to `trait_score_level_directions` as in the supplied code). Metadata-specific score-label mappings should be checked before expensive runs.
- Static checks (`py_compile`, `bash -n`) passed. GPU training and complete integration cannot be tested here because project `utils.py`, metadata, target split files, and the Transformers/PEFT dependencies are not present.
