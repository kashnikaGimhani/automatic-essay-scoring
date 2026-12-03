#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V53_P2_BM
#SBATCH -o single_trait_org_v53_P2_BM.out
#SBATCH -e single_trait_org_v53_P2_BM.err
#SBATCH --partition=bigmem
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Place base_aes.py in single_trait_scorer_v53/ adjacent to ../utils.py.
python3 single_trait_scorer_v53/base_aes.py \
  --data_path ../data/new_split_data/canonical_essays.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --evidence_dir ../data/sentence_annotation_data/ORG \
  --output_dir outputs_single_trait_v53_BM/base_prompt2 \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 0 \
  --max_length 512 \
  --max_windows 0 \
  --essay_model_name microsoft/deberta-v3-base \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --sentence_heads 8 \
  --sentence_layers 1 \
  --sentence_ffn 1536 \
  --relevance_weight 0.5 \
  --polarity_weight 0.5 \
  --essays_per_prompt 300 \
  --target_ratio 3.0 \
  --score_balance_strength 0.5 \
  --alpha 0.6 \
  --positive_only_fraction 0.05 \
  --selection_seed 42 \
  --selection_mode heuristic \
  --regression_weight 1.0 \
  --score_scaling trates_grade \
  --annotation_policy draft \
  --paes_split_ids ../data/new_split_data/paes_split_ids.json \
  --save_split_files \
  --run_zero_shot_eval

  # python3 single_trait_scorer_v54/base_aes.py \
  # --data_path ../data/new_split_data/canonical_essays.tsv \
  # --paes_split_ids ../data/new_split_data/paes_split_ids.json \
  # --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  # --evidence_dir ../data/sentence_annotation_data/ORG \
  # --output_dir single_trait_scorer_v54/validation_org_prompt1 \
  # --heldout_prompt 1 \
  # --trait organization \
  # --annotation_policy draft \
  # --validate_only

