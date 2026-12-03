#!/bin/bash
#SBATCH --job-name=TRAIT_PAIR_SIM
#SBATCH -o trait_pair_similarity.out
#SBATCH -e trait_pair_similarity.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Put test_trait_pair_similarity.py in rubric_scorer_v3/ beside base_aes.py.
# Only the correct rubric is needed for within-condition trait-pair comparisons.
python3 rubric_scorer_v3/investi_v2.py \
  --code_dir rubric_scorer_v3 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_rubric_scorer_v3 \
  --adapt_root rubric_v3_r30/run_30_crossed \
  --correct_rubric ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --run_ids all \
  --score_rubric_text_field cross_attention_score_texts \
  --batch_size 2 \
  --output_dir rubric_v3_r30/trait_pair_similarity_results \
  --strict
