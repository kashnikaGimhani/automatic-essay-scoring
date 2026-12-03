#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V40
#SBATCH -o single_trait_org_v40.out
#SBATCH -e single_trait_org_v40.err
#SBATCH --partition=bigmem
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Place base_aes.py in single_trait_scorer_sum_aux_rel/ adjacent to ../utils.py.
python3 single_trait_scorer_v40/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --evidence_dir ../data/evidence_annotation \
  --output_dir outputs_single_trait_v40/base_prompt2 \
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
  --regression_weight 1.0 \
  --annotation_policy draft \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

# Annotation layout: ../data/evidence_annotation/P1/train_annotated.json
#                    ../data/evidence_annotation/prompt_1/test_annotated.json
# Source-prompt train AND test annotations can supervise source-training essays
# when those essays are selected by the ORIGINAL dataset train/dev split.
# Target prompt test_annotated is always evaluation-only.
# Logs in each seed folder: annotation_split_coverage.json.
# For experiments with AI-draft annotations, replace --annotation_policy verified
# by --annotation_policy draft (silver supervision, NOT human-verified).
# For target few-shot training, explicitly add --include_target_train_annotations,
# but do NOT treat that experiment as a zero-shot BASE result.

# Relevance-only policy: SUPPORT=1, NEUTRAL=0, ALL CONTEXT=0,
# COUNTER/unknown/unannotated=-100 (masked); NO polarity task.
# Sentence features: 768D contextual sentence vectors; no relevance concatenation.
# Masked unweighted SUM -> LayerNorm(768) -> regression MLP 768->256->64->1.
# No BiLSTM, attention pooling, or relevance statistics in scoring.
# Loss = 1.0*score MSE + 0.5*masked relevance BCE.
# Base experiments keep P2 held out; test annotations are evaluation-only.

#v33 with relevance only used as a supervision signal for scoring, but no relevance features concatenated to the essay representation.
