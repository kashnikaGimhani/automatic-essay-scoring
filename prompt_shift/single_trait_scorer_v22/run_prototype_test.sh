#!/bin/bash
#SBATCH --job-name=V22_PROTO_TEST
#SBATCH -o v22_proto_test.out
#SBATCH -e v22_proto_test.err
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

# No training or checkpoint changes. Place test_prototype_matching.py next to
# V22 base_aes.py and lora_adaptor.py in single_trait_scorer_v22/.
python3 single_trait_scorer_v22/test_prototype_matching.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v22 \
  --adaptation_root outputs_single_trait_v22_lora/run_30_crossed \
  --output_dir outputs_single_trait_v22_prototype_test \
  --heldout_prompts 2 \
  --trait organization \
  --shots 0,8,64 \
  --base_seeds 12,22,32,42,52 \
  --split_seeds 12,22,32,42,52 \
  --adaptation_seed 1001 \
  --repeat_adaptation_seed 2001 \
  --prototype_mode raw \
  --source_reference_cap 48 \
  --temperature 0.1 \
  --batch_size 2 \
  --num_workers 2 \
  --sep $'\t' \
  --skip_existing \
  --fail_on_missing
