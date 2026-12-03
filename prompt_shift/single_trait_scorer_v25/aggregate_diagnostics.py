#!/usr/bin/env python3
"""Regenerate V25 aggregated CSVs without GPU or transformer dependencies."""
import argparse, os, glob, re, json
import pandas as pd
import numpy as np

def dump(obj,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,'w') as f:json.dump(obj,f,indent=2,default=lambda v:float(v) if isinstance(v,np.generic) else str(v),allow_nan=True)

def _repair_aggregation_metadata(frame, path):
    """Repair older diagnostic CSVs whose centroid routines omitted heldout_prompt.

    Only infer information from the known output folder path, never guess a prompt.
    """
    frame = frame.copy()
    normalized = str(path).replace(os.sep, '/')
    prompt_match = re.search(r'(?:^|/)heldout_([^/]+)(?:/|$)', normalized)
    if 'heldout_prompt' not in frame.columns or frame['heldout_prompt'].isna().all():
        if prompt_match is not None:
            frame['heldout_prompt'] = prompt_match.group(1)
    elif prompt_match is not None:
        frame['heldout_prompt'] = frame['heldout_prompt'].fillna(prompt_match.group(1))
    if 'fewshot_k' not in frame.columns or frame['fewshot_k'].isna().all():
        shot_match = re.search(r'(?:^|/)k_(\d+)(?:/|$)', normalized)
        if shot_match is not None:
            frame['fewshot_k'] = int(shot_match.group(1))
        elif '/zero_base_seed_' in normalized:
            frame['fewshot_k'] = 0
    return frame

def aggregate_all(root):
    d=os.path.join(root,'diagnostics_aggregate');os.makedirs(d,exist_ok=True)
    # Gather all completed runs (including resumed runs) and write separate cross-run tables.
    sources={
      'stream_geometry':['gold_supported_top1','matching_target_mass','matching_gold_vs_wrong_margin',
         'ordinal_pair_accuracy','ordinal_margin_satisfaction','matching_entropy','learned_pool_entropy',
         'matching_vs_learned_pool_cosine','matching_vs_learned_pool_l1',
         'matching_weight_on_gold','learned_weight_on_gold',
         'pooled_raw_norm','pooled_relative_norm','relative_to_raw_norm_ratio','stream_cosine',
         'attention_entropy','attention_top_token','essay_pre_cosine_mean',
         'rubric_pre_cosine_mean','raw_cosine_mean','relative_cosine_mean'],
      'within_essay_level_pairs':['cosine'],
      'candidate_level_features':['matching_logit','matching_prob','learned_weight',
                                   'soft_target','raw_norm','relative_norm'],
      'gold_score_centroids':['within_centroid_cosine'],
      'gold_centroid_pairs':['cosine','euclidean'],
      'prediction_interventions':['qwk','rmse','raw_rmse','mae','bias','exact','within_one'],
      'calibration_by_gold':['mean_raw_prediction','mean_error','mae','within_one'],
      'prototype_alignment_summary':['covered_fraction','exact_on_covered','within_one','gold_wrong_margin']
    }
    for name,cols in sources.items():
        paths=glob.glob(os.path.join(root,'heldout_*','**','diagnostics',name+'.csv'),recursive=True)
        paths+=glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*',name+'.csv'))
        paths=sorted(set(paths));frames=[]
        for path in paths:
            try:
                df=pd.read_csv(path)
                if len(df):
                    frames.append(_repair_aggregation_metadata(df,path))
            except (OSError,pd.errors.EmptyDataError):continue
        if not frames:continue
        allrows=pd.concat(frames,ignore_index=True)
        allrows.to_csv(os.path.join(d,'all_'+name+'.csv'),index=False)
        # Never group on a column not actually present. The original code raised
        # KeyError: 'heldout_prompt' for centroid CSVs from older diagnostics.
        group=[c for c in ('heldout_prompt','fewshot_k') if c in allrows.columns]
        for x in ('condition','feature','mode','ordinal_gap','gold_distance','gold_norm',
                  'gold_a','gold_b','gold_score','candidate_index','level_a','level_b','reference_kind',
                  'level_gap','normalized_score_gap','fixed_level_index','stream'):
            if x in allrows.columns and (x!='candidate_index' or name=='candidate_level_features'):
                group.append(x)
        vals=[c for c in cols if c in allrows.columns and c not in group]
        if not group:
            print('WARNING: skipping ungroupable diagnostic',name,flush=True)
            continue
        if not all(c in allrows.columns for c in ('heldout_prompt','fewshot_k')):
            print('WARNING: incomplete grouping metadata for',name,'grouping by',group,flush=True)
        if vals:
            for col in vals:
                allrows[col]=pd.to_numeric(allrows[col],errors='coerce')
            agg=allrows.groupby(group,dropna=False)[vals].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join([str(q) for q in c if q]) if isinstance(c,tuple) else c for c in agg.columns]
            agg.to_csv(os.path.join(d,'aggregate_'+name+'.csv'),index=False)
    # Per-run averages ensure each run contributes equally regardless of batch composition.
    paths=glob.glob(os.path.join(root,'heldout_*','**','diagnostics','diagnostic_summary.json'),recursive=True)
    paths+=glob.glob(os.path.join(root,'heldout_*','diagnostics','zero_base_seed_*','diagnostic_summary.json'))
    summaries=[]
    for file in sorted(set(paths)):
        try:
            with open(file) as f:summaries.append(json.load(f))
        except (OSError,ValueError):pass
    if summaries:
        frame=pd.DataFrame(summaries)
        id_cols=[c for c in ('heldout_prompt','fewshot_k','base_seed','split_seed','adaptation_seed') if c in frame.columns]
        if id_cols:frame=frame.drop_duplicates(subset=id_cols,keep='last')
        frame.to_csv(os.path.join(d,'diagnostic_run_summary_all.csv'),index=False)
        metrics=[c for c in frame if (c.endswith(('_mean','_qwk','_rmse','_mean_abs_normalized_shift','_covered_accuracy'))) and pd.api.types.is_numeric_dtype(frame[c])]
        keys=[c for c in ('heldout_prompt','fewshot_k') if c in frame.columns]
        if keys and metrics:
            for col in metrics:frame[col]=pd.to_numeric(frame[col],errors='coerce')
            agg=frame.groupby(keys,dropna=False)[metrics].agg(['mean','std','count']).reset_index()
            agg.columns=['_'.join([str(q) for q in c if q]) if isinstance(c,tuple) else c for c in agg.columns]
            agg.to_csv(os.path.join(d,'diagnostic_run_summary_aggregate.csv'),index=False)
    manifest={'grouping':'zero-shot five unique base seeds; each requested few-shot K has thirty crossed runs',
              'notice':'Group-level diagnostics are descriptive. Attention concentration is not automatically faithful evidence.',
              'zero_shot_independence':'Do not interpret duplicate zero-shot predictions across 30 repeated splits as independent trials.',
              'files':sorted(os.listdir(d))}
    dump(manifest,os.path.join(d,'README.json'))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Rebuild V25 diagnostic aggregates")
    parser.add_argument("--output_root",default="outputs_single_trait_v25_lora/run_30_crossed")
    args=parser.parse_args()
    if not os.path.isdir(args.output_root):
        raise FileNotFoundError(args.output_root)
    aggregate_all(args.output_root)
    print("Aggregates:",os.path.join(args.output_root,"diagnostics_aggregate"))
