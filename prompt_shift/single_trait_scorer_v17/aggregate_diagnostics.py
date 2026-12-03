#!/usr/bin/env python3
"""Aggregate V17 diagnostics across 30 crossed LoRA runs, grouped by shot/condition."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

FILES=('condition_metrics.csv','d1_essay_matching.csv','d1_level_matching.csv',
       'd2_within_essay_representation_pairs.csv','d2_cross_level_Z_vs_P.csv',
       'd3_gold_score_group_representations.csv','d3_gold_score_centroid_pairs.csv',
       'd4_prototype_reliability.csv','d4_source_prototype_anchor_pairs.csv',
       'd7_mil_reliability.csv','d10_temperature_per_essay.csv',
       'd11_score_distribution.csv','d11_score_group_bias.csv')

def aggregate_results(root):
    root=Path(root)
    out=root/'diagnostics_aggregate';out.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        files=list(root.glob('heldout_*/diagnostics/zero_base_seed_*/'+name))
        files+=list(root.glob('heldout_*/run_*/k_*/diagnostics/'+name))
        if not files: continue
        frames=[]
        for file in files:
            try: frames.append(pd.read_csv(file))
            except pd.errors.EmptyDataError: continue
        if not frames: continue
        df=pd.concat(frames,ignore_index=True)
        df.to_csv(out/('all_'+name),index=False)
        groups=['heldout_prompt','shot']
        if 'condition' in df.columns:groups+=['condition']
        if 'component' in df.columns:groups+=['component']
        if 'level_distance' in df.columns:groups+=['level_distance']
        if 'score_distance' in df.columns:groups+=['score_distance']
        if 'dataset_score' in df.columns:groups+=['dataset_score']
        if 'gold_score' in df.columns:groups+=['gold_score']
        if 'temperature' in df.columns:groups+=['temperature']
        if 'rubric_level' in df.columns:groups+=['rubric_level']
        if 'anchor_a' in df.columns:groups+=['anchor_a','anchor_b']
        exclude=set(groups+['run_id','base_seed','split_seed','adaptation_seed','idx','essay_id','is_repeat','z_level','prototype_level','level_a','level_b'])
        numbers=[c for c in df.select_dtypes(include='number').columns if c not in exclude and c not in ('shot',)]
        # Per-run means followed by across-run SD (not pooled essay-level SD).
        ids=groups+['base_seed','split_seed','adaptation_seed','run_id']
        perrun=df.groupby(ids,dropna=False)[numbers].mean().reset_index()
        perrun.to_csv(out/('by_run_'+name),index=False)
        if len(numbers):
            agg=perrun.groupby(groups,dropna=False)[numbers].agg(['mean','std','count'])
            agg.columns=['_'.join(x) for x in agg.columns]
            agg.reset_index().to_csv(out/('aggregate_'+name),index=False)
    print('[V17 DIAG] Aggregated outputs:',out,flush=True)

if __name__=='__main__':
    aggregate_results(sys.argv[1])
