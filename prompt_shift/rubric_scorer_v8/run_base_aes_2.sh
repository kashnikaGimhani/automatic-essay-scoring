#!/bin/bash
#SBATCH --job-name=BASE_RUBRIC_SCORER_V8
#SBATCH -o base_rubric_scorer_v8.out
#SBATCH -e base_rubric_scorer_v8.err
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

# Keep base_rubric_level_scorer.py in the same project layout as your existing scripts.
python3 rubric_scorer_v8/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_rubric_scorer_v8/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name roberta-base \
  --score_rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --alignment_hidden 512 \
  --mil_max_sentences 48 \
  --mil_guidance_strength 1.0 \
  --semantic_model_name sentence-transformers/all-MiniLM-L6-v2 \
  --semantic_cache_dir semantic_embedding_cache \
  --semantic_batch_size 64 \
  --semantic_weight 1.0 \
  --semantic_temperature 0.2 \
  --pooling_type mean \
  --lr 2e-5 \
  --cross_attn_lr 1e-4 \
  --alignment_lr 1e-4 \
  --regression_weight 1.0 \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

# same rubric scorer v3 archi with Hierarchical trait-conditioned MIL sentence selection as in v6 and semantic similarity and sparse attention. (Pretrained Semantic Similarity + Trait-Conditioned MIL + Sparse Attention (entmax15))