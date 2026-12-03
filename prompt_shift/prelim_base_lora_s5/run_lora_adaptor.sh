#!/bin/bash
#SBATCH --job-name=BASE_LORA
#SBATCH -o base_lora.out
#SBATCH -e base_lora.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=10:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
set -x

trap 'echo "Error at line $LINENO"; exit 1' ERR

module load GCCcore/11.2.0
module load Python/3.9.6

source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 prelim_base_lora_s5/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_base_prelim \
  --base_checkpoint_template "base_prompt{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --output_root lora_base_prelim/run1_seed_matched \
  --heldout_prompts 8 \
  --seeds 12,22,32,42,52 \
  --fewshot_sizes 8,16,32,64,128 \
  --loss_type mse \
  --num_epochs 15 \
  --lr 5e-4 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value \
  --strict_seed_match \
  --qwk_results_dirname qwk_results_8 \
  --sep $'\t'
