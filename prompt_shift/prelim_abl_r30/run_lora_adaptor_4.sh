#!/bin/bash
#SBATCH --job-name=LORA_ABL_4
#SBATCH -o lora_abl_4.out
#SBATCH -e lora_abl_4.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
set -x

trap 'echo "Error at line $LINENO"; exit 1' ERR

module load GCCcore/11.2.0
module load Python/3.9.6

source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 prelim_abl_r30/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_prelim_fusion_abl \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template "{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --strict_seed_match \
  --output_root prelim_abl_r30/run_30_crossed \
  --qwk_results_dirname qwk_results_4 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 4 \
  --fewshot_sizes 8,16,32,64 \
  --seeds 12,22,32,42,52 \
  --base_seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template dev_{k}.tsv \
  --loss_type mse \
  --num_epochs 30 \
  --lr 5e-4 \
  --cross_attn_lr 2e-4 \
  --regressor_lr 5e-4 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name roberta-base \
  --rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --cross_attn_direction auto \
  --disable_rubric_context_fusion \
  --fusion_init 0.1 \
  --pooling_type auto \
  --head_attn_heads 8 \
  --disable_threshold_tuning \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value \
  --sep $'\t'

# --num_epochs 15 changed from 30

# Ablation note: --disable_rubric_context_fusion keeps the cross-attention path available but removes the rubric-context term from the final fusion layer.

# --disable_cross_attention \
# --disable_rubric_context_fusion \