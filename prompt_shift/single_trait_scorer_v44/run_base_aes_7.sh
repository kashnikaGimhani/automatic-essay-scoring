#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V44_P7
#SBATCH -o single_trait_org_v44_P7.out
#SBATCH -e single_trait_org_v44_P7.err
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

# Place base_aes.py in single_trait_scorer_v44/ adjacent to ../utils.py.
python3 single_trait_scorer_v44/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --evidence_dir ../data/evidence_annotation \
  --output_dir outputs_single_trait_v44/base_prompt7 \
  --heldout_prompt 7 \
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
  --regression_weight 1.0 \
  --score_scaling trates_grade \
  --annotation_policy draft \
  --paes_split_dir ../data/PAES-data \
  --context_relevance conditional \
  --context_polarity include \
  --save_split_files \
  --run_zero_shot_eval

# Annotation layout: ../data/evidence_annotation/P1/train_annotated.json
#                    ../data/evidence_annotation/prompt_1/test_annotated.json
# Source-prompt train AND test annotations can supervise source-training essays
# when those essays are selected by the ORIGINAL dataset train/dev split.
# Target prompt test_annotated is always evaluation-only.
# Logs in each seed folder: annotation_split_coverage.json.
# For experiments with AI-draft annotations, replace --annotation_policy verified
# by --annotation_policy draft (silver supervision, NOT human-verified).
# For target few-shot training, explicitly add --include_target_train_annotations,
# but do NOT treat that experiment as a zero-shot BASE result.

# V26B rule: SUPPORT=1; NEUTRAL=0; CONTEXT POSITIVE/NEGATIVE masked;
# CONTEXT NONE/MIXED=0; COUNTER masked (not specified as 0 or 1).
# Evaluation evidence losses average over supervised sentences, not batches.

# V31: LayerNorm(768D sentence) + MLP(5D evidence -> 32D); BiLSTM(800 -> 384x2), then attention pooling.
# Evidence statistics are log1p of five sums (NOT means).
# COUNTER relevance is masked; its explicitly labeled polarity is supervised.

# BiLSTM uses packed sentence sequences so padding never changes backward states.

# V34 relevance polarity features are projected before concating to sentencse features.

#v34 with TRATES scaling method

# V44: fixed PAES train/dev/test membership for all seeds.
# Same V43 dual evidence heads, TRATES scaling, and evidence-projected BiLSTM.
# Valid original rows retain legacy Pandas parsing; only known malformed IDs 10534/10535 repaired.

#v43 with fixed dataset
