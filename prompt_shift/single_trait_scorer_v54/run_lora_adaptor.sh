#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_V30
#SBATCH -o lora_single_trait_v30.out
#SBATCH -e lora_single_trait_v30.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
trap 'echo "Error at line $LINENO"; exit 1' ERR
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Required: single_trait_scorer_v30/base_aes.py is exactly the uploaded OA-ESR V30 BiLSTM (V30) base script.
# Save lora_adaptor_v30.py as lora_adaptor.py beside it and keep ../utils.py in the parent directory.
# Base checkpoints: outputs_single_trait_v30/base_prompt2/seed_{seed}/best_checkpoint
# Annotation folders: ../data/evidence_annotation/P1/{train_annotated,test_annotated}.json ... P8/
# Target few-shot splits: target_splits_v3/heldout_2/seed_{seed}/fewshot_K.tsv, dev_K.tsv
# Fixed target test: target_splits_v3/heldout_2/test.tsv
# Target TRAIN evidence only from P2/train_annotated; target TEST evidence only P2/test_annotated.
python3 single_trait_scorer_v30/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v30 \
  --base_checkpoint_template 'base_prompt{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --output_root outputs_single_trait_v30_lora/run_30_crossed \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --evidence_dir ../data/evidence_annotation \
  --heldout_prompts 2 \
  --trait organization \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --strict_seed_match \
  --dev_file_template 'dev_{k}.tsv' \
  --num_epochs 30 \
  --patience 5 \
  --lr 5e-4 \
  --alignment_lr 5e-4 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 0 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --annotation_policy draft \
  --context_relevance conditional \
  --context_polarity include \
  --regression_weight 1.0 \
  --relevance_weight 0.5 \
  --polarity_weight 0.5 \
  --sep $'\t' \
  --run_diagnostics \
  --diagnostic_shots 0,8,64 \
  --diagnostic_max_essays 128 \
  --save_split_files \
  --skip_existing

# Diagnostics at K=0,8,64; 128 fixed heldout essays per evaluated checkpoint for representation probes.
# Fixed target test QWK/RMSE evaluated on all test essays.
# --require_target_train_evidence optionally enforces nonzero target sentence supervision.

# Diagnostics: evidence features, NONE/POS/NEG/MIX, BiLSTM order, attention, five log1p stats, score calibration.
# Output directories are unique to V30; full test only after dev-based checkpoint selection.
