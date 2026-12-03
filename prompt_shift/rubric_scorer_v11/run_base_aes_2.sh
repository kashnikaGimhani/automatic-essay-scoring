#!/bin/bash
#SBATCH --job-name=BASE_RUBRIC_SCORER_V11
#SBATCH -o base_rubric_scorer_v11.out
#SBATCH -e base_rubric_scorer_v11.err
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
python3 rubric_scorer_v11/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_rubric_scorer_v11/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name fasttext-mlp \
  --fasttext_vectors ../data/wiki-news-300d-1M.vec \
  --fasttext_dim 300 \
  --fasttext_mlp_hidden 256 \
  --rubric_lr 1e-4 \
  --score_rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --alignment_hidden 512 \
  --mil_max_sentences 48 \
  --trait_adapter_bottleneck 32 \
  --trait_mil_hidden 64 \
  --trait_attention_rank 8 \
  --trait_regression_hidden 64 \
  --mil_guidance_strength 1.0 \
  --pooling_type mean \
  --lr 2e-5 \
  --cross_attn_lr 1e-4 \
  --alignment_lr 1e-4 \
  --regression_weight 1.0 \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

# Pretrained FastText vectors + trainable rubric MLP on shared scorer.
# Provide the extracted pretrained English .vec file at --fasttext_vectors.
# The FastText vector file is NOT bundled in this output.
# New lightweight trait-specific MIL/evidence/QKV/regression residuals on shared scorer.
#same Hierarchical trait-conditioned MIL sentence selection followed by score-level attention but with trait specific reciduals and adaptors.