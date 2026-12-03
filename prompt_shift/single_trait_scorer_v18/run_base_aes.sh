#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V18
#SBATCH -o single_trait_org_v18.out
#SBATCH -e single_trait_org_v18.err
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

# Copy base_aes_joint_prototype_v18.py to single_trait_scorer_v18/base_aes.py
# Effective batch=4 (microbatch 1 x grad accumulation 4), to reduce GPU RAM.
# Joint cross-encoder computes one essay+rubric pair per candidate, much heavier than v17.
python3 single_trait_scorer_v18/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_v18/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --grad_accum_steps 4 \
  --eval_batch_size 4 \
  --prototype_batch_size 2 \
  --pair_chunk_size 2 \
  --max_length 480 \
  --essay_token_budget 345 \
  --rubric_token_budget 128 \
  --essay_model_name microsoft/deberta-v3-base \
  --score_rubric_text_field cross_attention_score_texts \
  --prototype_dim 256 \
  --prototype_hidden 512 \
  --prototype_anchors 11 \
  --prototype_bandwidth 0.12 \
  --prototype_alpha 0.5 \
  --prototype_temperature 0.1 \
  --prototype_refresh_epochs 1 \
  --match_ce_weight 0.25 \
  --ordinal_weight 0.1 \
  --ordinal_margin 0.2 \
  --attraction_weight 0.1 \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --regression_weight 1.0 \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

#v17 extension with Rubric-Conditioned Prototype Spaces with Joint Self-Attention and prototype bank is constructed from gold-rubric-conditioned joint representations, not MIL representations.
