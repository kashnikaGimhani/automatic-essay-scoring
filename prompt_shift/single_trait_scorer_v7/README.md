# Model C2: Dual DeBERTa-v3 + source-training rubric LoRA

Base architecture preserved from supplied Model C2, except for the encoder configuration and rubric LoRA adaptation.

## Important changes
- Essay backbone: `microsoft/deberta-v3-base` (full fine-tuning in source/base training).
- Rubric backbone: independent `microsoft/deberta-v3-base` (pretrained weights frozen; **LoRA query_proj/value_proj** trained in source/base training).
- Rubric encoder LoRA: rank 8, alpha 16, dropout .1, base LR 1e-5. Configurable with `--rubric_lora_*` flags.
- Source checkpoint contains the trained LoRA-wrapped rubric model's state dict and LoRA hyperparameters. Adaptation rebuilds that same wrapper and loads it strictly.
- Few-shot adaptation introduces LoRA on **essay** DeBERTa (`query_proj,value_proj`), retaining all source-trained rubric LoRA values.
- By default rubric LoRA stays **frozen during target few-shot adaptation** to avoid overfitting; pass `--adapt_rubric_lora --rubric_lora_lr 1e-5` to unfreeze and update it.
- Existing C2 rubric-level conditional bottleneck gate, cross-attention, matching classifier, score-prior fusion, losses, token limits, scores, QWK and 30-run schedule are unchanged.
- Distinct output root locations in SLURM scripts prevent overwriting C2 outputs.

## Run
Place the five files under `single_trait_scorer_deberta_lora/`, alongside the existing project `utils.py` (normally one directory above, as used in the originals). Launch the supplied SLURM scripts from the same directory you used before. Train the base model first.

## Dependencies
Requires PyTorch, transformers, peft, sentencepiece, scikit-learn, pandas, numpy, tqdm, and your existing `utils.py`, data, rubric JSON, and target split files. DeBERTa-v3 tokenization typically requires sentencepiece. Ensure the cluster has access to both pretrained checkpoints, or pre-cache them.

## Validation and notes
Python/shell syntax checks performed locally. Full end-to-end run on original corpus/GPUs has **not** been performed here because Hugging Face transformers/peft and project training data are unavailable in this environment.

The source-trained rubric LoRA *is not* a fully unfrozen rubric encoder. This is intentional: base DeBERTa weights are frozen while low-rank weights learn. The essay encoder stays fully trainable during source/base training.

The original implementation's use of prompt metadata and rubric score tokens is retained. To isolate semantic rubric meaning, test with cleaned descriptor-only texts and compare correct/shuffled/metadata-only rubric versions.
