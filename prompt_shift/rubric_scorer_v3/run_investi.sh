#!/bin/bash
#SBATCH --job-name=RUBRIC_REP_TEST_V1 
#SBATCH -o rubric_rep_test_v1.out
#SBATCH -e rubric_rep_test_v1.err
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

# Run from the same project working directory as your training scripts.
# Replace the two metadata filenames with your actual correct and switched JSON filenames.
python3 rubric_scorer_v3/investi.py \
  --code_dir rubric_scorer_v3 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_rubric_scorer_v3 \
  --adapt_root rubric_v3_r30/run_30_crossed \
  --correct_rubric ../data/asap_prompt_meta_v4.json \
  --swapped_rubric ../data/asap_meta_switched_traits.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --run_ids all \
  --score_rubric_text_field cross_attention_score_texts \
  --batch_size 2 \
  --visualize_essays 5 \
  --max_visualized_runs 1 \
  --output_dir rubric_v3_r30/investigation_results \
