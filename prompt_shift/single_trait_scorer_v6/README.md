# Model C2: rubric-conditioned evidence adapter

Model C2 extends the supplied C1 scripts. It preserves the one-trait scoring setup, source/target split protocol, five base seeds, 30 crossed adaptation runs, LoRA parameters, level matching objective, and numeric score prior.

## New module

`CriterionEvidenceAdapter` shares the same `768 -> 64 -> 768` bottleneck across valid rubric levels, but each level descriptor produces its own 64-dimensional sigmoid gate. The resulting adaptation is applied to essay token K/V **before** rubric-to-essay cross-attention. Only the evidence branch uses the adapter; essay-only regression is unchanged.

`H_adapt[l] = H + scale * Up( GELU(Down(H)) * sigmoid(W_gate * pooled_rubric[l] + b) )`

For a fair C1/C2 comparison, no additional loss or score-specific adapters are introduced. The final predicted score still combines the base regression prior and per-level matching logits. Missing traits remain label masked. Labeled essays must have an exact score-level descriptor in the JSON metadata.

## Outputs

The existing prediction columns and summary CSVs are preserved. Additionally, prediction CSVs contain `adapter_gate_by_level_<trait>`: mean sigmoid gate activation per valid rubric level. These are diagnostics, not evidence of semantic usage on their own. Check swapped/meaningless rubric test interventions and QWK changes.

## Run

Place this directory as `single_trait_scorer_c2` alongside your existing `utils.py` as in the current project layout. The unchanged dataset and metadata paths in the SLURM scripts must resolve from your submission directory. Run `sbatch run_base_aes_2.sh` followed by `sbatch run_lora_adaptor_2.sh` after verifying checkpoints.

Base checkpoints must be trained using this C2 architecture; C1 checkpoints cannot be loaded directly. To test only one base seed, change `--seeds` in the base SLURM script. The preserved adaptation protocol requires five base seeds and five split seeds, so one-seed adaptation needs a separate small-run protocol.

## Environment

Requires your project `utils.py`, Python packages PyTorch, transformers, peft, pandas, numpy, scikit-learn, tqdm, and your ASAP TSV, rubric JSON, and split files.
