#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V27
#SBATCH -o single_trait_org_v27.out
#SBATCH -e single_trait_org_v27.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Place base_aes_sumstat_v2.py as single_trait_scorer_sumstat_v2/base_aes.py; keep ../utils.py in parent.
python3 single_trait_scorer_v27/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --evidence_dir ../data/evidence_annotation \
  --output_dir outputs_single_trait_v27/base_prompt2 \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 0 \
  --max_length 512 \
  --max_windows 0 \
  --essay_model_name microsoft/deberta-v3-base \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --sentence_heads 8 \
  --sentence_layers 1 \
  --sentence_ffn 1536 \
  --relevance_weight 0.5 \
  --polarity_weight 0.5 \
  --regression_weight 1.0 \
  --annotation_policy draft \
  --context_relevance mask \
  --context_polarity include \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

# Annotation layout: ../data/evidence_annotation/P1/train_annotated.json
#                    ../data/evidence_annotation/P1/test_annotated.json
# Source-prompt train AND test annotations can supervise source-training essays
# when those essays are selected by the ORIGINAL dataset train/dev split.
# Target prompt test_annotated is always evaluation-only.
# Logs in each seed folder: annotation_split_coverage.json.
# Using --annotation_policy draft: proposed silver evidence labels, NOT human-verified.
# For target few-shot training, explicitly add --include_target_train_annotations,
# but do NOT treat that experiment as a zero-shot BASE result.

# Architecture: LayerNorm(unweighted sentence SUM) + log1p(relevance/positive/negative/mixed masses).
# Do NOT load prior OA-ESR V1 checkpoints into this model; architecture differs.

# polarity and relevance details combined seperatly as stats with the combined sentenc level reps at the end rep for regression.