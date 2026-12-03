#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_V13
#SBATCH -o lora_single_trait_v13.out
#SBATCH -e lora_single_trait_v13.err
#SBATCH --partition=bigmem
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
# Helps reduce allocator fragmentation; does not increase physical GPU memory.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 single_trait_scorer_v13/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v13 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template '{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --strict_seed_match \
  --output_root outputs_lora_single_trait_v13/lora_adaptation \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 2 \
  --trait organization \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template 'dev_{k}.tsv' \
  --loss_type mse \
  --regression_weight 1.0 \
  --ce_weight 1.0 \
  --num_epochs 30 \
  --patience 5 \
  --lr 5e-4 \
  --alignment_lr 5e-4 \
  --num_workers 1 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --sep $'\t'
