#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V23B
#SBATCH -o single_trait_org_v23b.out
#SBATCH -e single_trait_org_v23b.err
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

python3 single_trait_scorer_v23/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_v23b/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 1 \
  --max_length 512 \
  --essay_token_budget 370 \
  --rubric_token_budget 128 \
  --essay_model_name microsoft/deberta-v3-base \
  --score_rubric_text_field cross_attention_score_texts \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --cross_attn_heads 8 \
  --matching_hidden 256 \
  --ce_weight 0.1 \
  --ordinal_weight 0.0 \
  --ordinal_margin 0.5 \
  --prototype_hidden 256 \
  --prototype_dim 128 \
  --prototype_temperature 0.1 \
  --proto_ce_weight 0.1 \
  --proto_rank_weight 0.05 \
  --prototype_ordinal_margin 0.5 \
  --prototype_reference_batch_size 1 \
  --fusion_weight 0.0 \
  --exclude_prompt_id_in_essay_encoder \
  --pooling_hidden 256 \
  --regression_hidden 256 \
  --regression_weight 1.0 \
  --loss_type mse \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

