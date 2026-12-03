#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_V29
#SBATCH -o lora_single_trait_v29.out
#SBATCH -e lora_single_trait_v29.err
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

# Put script as single_trait_scorer_v29/lora_adaptor.py, beside uploaded baseline base_aes.py.
# Keep ../utils.py available as in base training. Requires peft, transformers, torch, sklearn.
# No evidence annotations are read or used. Only normalized Organization score MSE.
# Base checkpoints: outputs_single_trait_v29/base_prompt2/seed_{seed}/best_checkpoint
# Split files: target_splits_v3/heldout_2/seed_{seed}/{fewshot_K,dev_K}.tsv
# Target fixed test: target_splits_v3/heldout_2/test.tsv
python3 single_trait_scorer_v29/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v29 \
  --base_checkpoint_template 'base_prompt{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --output_root outputs_single_trait_v29_lora/run_30_crossed \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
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
  --sep $'\t' \
  --run_diagnostics \
  --diagnostic_shots 0,8,64 \
  --diagnostic_max_essays 128 \
  --save_split_files \
  --skip_existing

# 30 runs at EACH K; 5 unique zero-shot base checkpoints (K=0).
# Output: test QWK/RMSE and baseline-only representation/prediction diagnostics.
