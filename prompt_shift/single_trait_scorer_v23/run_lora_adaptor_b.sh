#!/bin/bash
#SBATCH --job-name=LORA_V23B_BGM
#SBATCH -o lora_single_trait_v23b_bgm.out
#SBATCH -e lora_single_trait_v23b_bgm.err
#SBATCH --partition=bigmem
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
trap 'echo "Error at line $LINENO"; exit 1' ERR
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Put base_aes.py, lora_adaptor.py, diagnostics_v23.py in single_trait_scorer_v23/.
# Fixed test across 30 crossed runs; independent fresh base + LoRA per K.
python3 single_trait_scorer_v23/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v23b \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template '{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --strict_seed_match \
  --output_root outputs_single_trait_v23b_lora_bgm/run_30_crossed \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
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
  --ce_weight 0.1 \
  --ordinal_weight 0.0 \
  --ordinal_margin 0.5 \
  --proto_ce_weight 0.1 \
  --proto_rank_weight 0.05 \
  --prototype_ordinal_margin 0.5 \
  --prototype_temperature 0.1 \
  --prototype_reference_batch_size 1 \
  --fusion_weight 0.0 \
  --num_epochs 30 \
  --patience 5 \
  --lr 5e-4 \
  --alignment_lr 5e-4 \
  --batch_size 1 \
  --eval_batch_size 2 \
  --grad_accum_steps 4 \
  --num_workers 2 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --sep $'\t' \
  --run_diagnostics \
  --diagnostic_shots 0,8,64 \
  --skip_existing
