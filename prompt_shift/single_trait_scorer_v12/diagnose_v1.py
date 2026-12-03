#!/usr/bin/env python3
"""Test-only D1--D5 diagnostics for the supplied Method-2 v12 scorer.

Put this script beside base_aes.py and lora_adaptor.py. Uses the existing
base and trainable-adapter checkpoints, fixed held-out test.tsv, and never
optimizes parameters or changes saved checkpoints.
"""
import argparse
import gc
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score

from base_aes import (RubricLevelAESDataset, load_prompt_meta, get_score_level_rubric_items)
from lora_adaptor import load_base_model, apply_lora_to_essay_encoder
from utils import (normalize_prompt_id, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   get_range_for_trait, masked_mean_pool)


def arguments():
    p = argparse.ArgumentParser(description='D1-D5 Method-2 test-only diagnostics, zero and LoRA-adapted')
    p.add_argument('--base_root', default='outputs_single_trait_v12')
    p.add_argument('--adapt_root', default='outputs_lora_single_trait_v12/lora_adaptation')
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--prompt_meta_json', default='../data/asap_prompt_meta_v4.json')
    p.add_argument('--data_path', default='../data/asap_train_with_all_traits.tsv')
    p.add_argument('--output_dir', default='method2_diagnostics_d1_d5')
    p.add_argument('--heldout_prompt', default='2')
    p.add_argument('--trait', default='organization')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--fewshot_sizes', default='8,16')
    p.add_argument('--run_ids', default='all', help='all or comma-separated schedule IDs e.g. 1,2,26')
    p.add_argument('--stages', default='both', choices=['both','zero','adapted'])
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--max_length', type=int, default=480)
    p.add_argument('--rubric_max_length', type=int, default=256)
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--top_n', type=int, default=3)
    p.add_argument('--max_evidence_essays', type=int, default=30, help='Per stage/run; 0 exports all')
    p.add_argument('--mil_strengths', default='1.0,0.0', help='D3 inference-time interventions')
    p.add_argument('--strict_missing', action='store_true')
    return p.parse_args()


def ints(s): return [int(x.strip()) for x in s.split(',') if x.strip()]


def safe_qwk(g, p):
    if len(g) < 2 or len(set(g)) < 2: return float('nan')
    return float(cohen_kappa_score(g, p, weights='quadratic'))


def snap(x, lo, hi, step):
    return np.clip(np.floor((np.asarray(x)-lo)/step + 0.5)*step+lo, lo, hi)


def score_metrics(df, method, step):
    a = df.dropna(subset=['gold',method]); lo,hi = float(a['score_min'].iloc[0]),float(a['score_max'].iloc[0])
    gold = a.gold.to_numpy(float); raw = a[method].to_numpy(float)
    rounded = snap(raw,lo,hi,step)
    return dict(n=len(a),qwk=safe_qwk(gold,rounded),rounded_rmse=float(np.sqrt(np.mean((gold-rounded)**2))),
                raw_rmse=float(np.sqrt(np.mean((gold-raw)**2))),exact_accuracy=float(np.mean(gold==rounded)),
                within_one=float(np.mean(np.abs(gold-rounded)<=1)),bias=float(np.mean(raw-gold)))


def norm_cos(v):
    v = np.asarray(v,float); norm = np.linalg.norm(v,axis=-1,keepdims=True)
    return (v/np.maximum(norm,1.e-9)) @ (v/np.maximum(norm,1.e-9)).T


def sentences_from_text(text):
    text = str(text); starts = [0]
    for match in re.finditer(r'[.!?]+(?:["\'\)\]]*)\s+|\n+', text):
        if match.end()<len(text): starts.append(match.end())
    starts=sorted(set(starts))
    return [text[a:b].strip() for a,b in zip(starts, starts[1:]+[len(text)])]


def load_dataset(args, base_dir, checkpoint, test_df, metadata, full_df):
    essay_tok = AutoTokenizer.from_pretrained(str(base_dir), use_fast=True)
    rubric_dir = base_dir/'rubric_tokenizer'
    rubric_tok = AutoTokenizer.from_pretrained(str(rubric_dir) if rubric_dir.exists() else checkpoint['rubric_model_name'], use_fast=True)
    trait = args.trait
    ds = RubricLevelAESDataset(test_df, essay_tok, rubric_tok, [trait], 'essay_set', 'essay',
        build_prompt_text_map(), build_score_ranges_from_hardcoded(), build_global_trait_fallback(full_df,[trait]),
        args.max_length,args.rubric_max_length,metadata,args.score_rubric_text_field,
        False,1200, bool(checkpoint.get('include_prompt_id_in_essay_encoder',True)),
        int(checkpoint.get('mil_max_sentences',48)))
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers)
    return ds,loader


def heatmap_csv(csv_path, title, png_path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        frame=pd.read_csv(csv_path,index_col=0)
        if frame.empty:return
        mat=frame.to_numpy(dtype=float)
        fig,ax=plt.subplots(figsize=(max(5,0.85*len(frame.columns)+2),max(4,0.7*len(frame)+2)))
        im=ax.imshow(mat,aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(frame.columns)),[str(x) for x in frame.columns],rotation=35,ha='right')
        ax.set_yticks(range(len(frame.index)),[str(x) for x in frame.index])
        ax.set_xlabel('Rubric level');ax.set_ylabel('Actual score / rubric level')
        ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.8)
        fig.tight_layout();fig.savefig(png_path,dpi=160);plt.close(fig)
    except ImportError:
        pass


def d5_rubrics(model, ds, device, path, trait):
    pid=ds.prompt_ids[0]; cache=ds.prompt_rubric_cache[pid]
    n = int(cache['candidate_mask'][0].sum())
    ids=cache['input_ids'][0,:n].to(device)
    mask=cache['attention_mask'][0,:n].to(device)
    with torch.no_grad():
        original=model.rubric_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        raw=masked_mean_pool(original,mask)
        proj=model.rubric_projection(raw)
    labels=[float(s) for s,_ in ds.rubric_items[pid][trait]]
    pd.DataFrame(norm_cos(raw.cpu().numpy()),index=labels,columns=labels).to_csv(path/'d5_minilm_embedding_cosine.csv')
    pd.DataFrame(norm_cos(proj.cpu().numpy()),index=labels,columns=labels).to_csv(path/'d5_projected_embedding_cosine.csv')
    heatmap_csv(path/'d5_minilm_embedding_cosine.csv','D5: MiniLM embedding cosine',path/'d5_minilm_embedding_cosine.png')
    heatmap_csv(path/'d5_projected_embedding_cosine.csv','D5: Projected rubric embedding cosine',path/'d5_projected_embedding_cosine.png')
    return labels


def run_pass(model, ds, loader, test_df, args, device, output_path, stage, base_seed, run_id, k, strength,
             evidence=False):
    model.eval(); model.mil_guidance_strength=float(strength)
    records=[]; evidence_rows=[]; level_rows=[]
    for batch in loader:
        with torch.inference_mode():
            out=model(batch['input_ids'].to(device),batch['attention_mask'].to(device),
                      batch['score_rubric_input_ids'].to(device),batch['score_rubric_attention_mask'].to(device),
                      batch['candidate_mask'].to(device),batch['candidate_values_norm'].to(device),
                      sentence_ids=batch['sentence_ids'].to(device),
                      trait_definition_ids=batch['trait_definition_ids'].to(device),
                      trait_definition_mask=batch['trait_definition_mask'].to(device),return_alignment=True)
        preds=out['preds'][:,0].float().cpu().numpy()
        probs=out['level_weights'][:,0].float().cpu().numpy()
        mil=out['mil_sentence_weights'][:,0].float().cpu().numpy()
        ev=out['evidence_sentence_weights'][:,0].float().cpu().numpy()
        present=out['mil_sentence_present'].cpu().numpy().astype(bool)
        for b, row_idx in enumerate(batch['idx'].tolist()):
            pid=ds.prompt_ids[row_idx]; src=test_df.iloc[row_idx]
            rubric_items=ds.rubric_items[pid][args.trait]
            rubric_raw=np.asarray([float(s) for s,_ in rubric_items])
            cm=batch['candidate_mask'][b,0].cpu().numpy()>0.5
            ps=probs[b,cm]; ps=ps/max(ps.sum(),1e-12)
            gold=float(src[args.trait]) if pd.notna(src[args.trait]) else float('nan')
            rng=get_range_for_trait(ds.score_ranges,pid,args.trait,ds.global_trait_fallback)
            lo,hi=float(rng['min']),float(rng['max'])
            # IMPORTANT: rubric candidate levels may differ from dataset score range.
            # rubric candidate normalized ordinal positions are translated to dataset units.
            ordinal = batch['candidate_values_norm'][b,0].cpu().numpy()[cm]
            levels=lo+ordinal*(hi-lo)
            argmax=float(levels[np.argmax(ps)])
            expected=float(np.dot(ps,levels))
            regression=float(lo+preds[b]*(hi-lo))
            valid_cls=int(batch['score_class_labels'][b,0].item())
            gold_prob=float(ps[valid_cls]) if 0<=valid_cls<len(ps) and math.isfinite(gold) else float('nan')
            margin=(gold_prob-float(np.max(np.delete(ps,valid_cls)))) if len(ps)>1 and 0<=valid_cls<len(ps) and math.isfinite(gold) else float('nan')
            meta=dict(stage=stage,base_seed=base_seed,run_id=run_id,fewshot_k=k,mil_strength=float(strength),
                      row_idx=int(row_idx),essay_id=src.get('essay_id',row_idx),gold=gold,score_min=lo,score_max=hi)
            record={**meta,'regression':regression,'rubric_argmax':argmax,'rubric_expected':expected,
                    'regression_minus_expected':regression-expected,
                    'gold_level_probability':gold_prob,'correct_level_margin':margin,
                    'rubric_entropy':-float(np.sum(ps*np.log(np.maximum(ps,1e-12)))),
                    'rubric_probability_json':json.dumps(ps.tolist()),
                    'rubric_candidate_raw_json':json.dumps(rubric_raw.tolist()),
                    'rubric_candidate_dataset_scale_json':json.dumps(levels.tolist())}
            for j,p in enumerate(ps):
                record[f'rubric_p_{j+1}']=float(p)
                level_rows.append({**meta,'rubric_candidate_index':j,'rubric_level_raw':float(rubric_raw[j]),
                                   'rubric_level_on_dataset_scale':float(levels[j]),'probability':float(p)})
            records.append(record)
            if evidence and (args.max_evidence_essays==0 or len(evidence_rows)<args.max_evidence_essays):
                sent=sentences_from_text(src['essay']); n=int(present[b].sum())
                mil_idx=np.flatnonzero(present[b]); ranks=mil_idx[np.argsort(-mil[b,mil_idx])[:args.top_n]]
                entry={**meta,'essay':src['essay'],'regression':regression,
                       'mil_top_indices':json.dumps([int(x) for x in ranks]),
                       'mil_top_weights':json.dumps([float(mil[b,x]) for x in ranks]),
                       'mil_top_text':json.dumps([sent[x] if x<len(sent) else '' for x in ranks],ensure_ascii=False)}
                for j,raw in enumerate(rubric_raw):
                    e=ev[b,j]; e=e[:len(present[b])]
                    e=np.where(present[b],e,-1)
                    chosen=np.argsort(-e)[:args.top_n]
                    entry[f'level_{raw:g}_top_indices']=json.dumps([int(x) for x in chosen])
                    entry[f'level_{raw:g}_top_weights']=json.dumps([float(e[x]) for x in chosen])
                    entry[f'level_{raw:g}_top_text']=json.dumps([sent[x] if x<len(sent) else '' for x in chosen],ensure_ascii=False)
                evidence_rows.append(entry)
    df=pd.DataFrame(records)
    output_path.mkdir(parents=True,exist_ok=True)
    df.to_csv(output_path/'d1_d2_essay_diagnostics.csv',index=False)
    pd.DataFrame(level_rows).to_csv(output_path/'d2_score_level_probabilities.csv',index=False)
    if evidence: pd.DataFrame(evidence_rows).to_csv(output_path/'d4_top_evidence_sentences.csv',index=False)
    rows=[]
    for method in ['regression','rubric_argmax','rubric_expected']:
        rows.append({**dict(stage=stage,base_seed=base_seed,run_id=run_id,fewshot_k=k,mil_strength=float(strength),method=method),
                     **score_metrics(df,method,args.round_step)})
    pd.DataFrame(rows).to_csv(output_path/'d1_prediction_comparison.csv',index=False)
    valid=df.dropna(subset=['gold'])
    probability_cols=[x for x in df.columns if re.fullmatch(r'rubric_p_\d+',x)]
    if not valid.empty:
        valid.groupby('gold')[probability_cols].mean().to_csv(output_path/'d2_probability_heatmap_data.csv')
        heatmap_csv(output_path/'d2_probability_heatmap_data.csv','D2: Mean rubric probabilities by true score',output_path/'d2_probability_heatmap.png')
        valid.groupby('gold')[['gold_level_probability','correct_level_margin','rubric_entropy','regression_minus_expected']].agg(['mean','count']).to_csv(output_path/'d2_score_level_diagnostics.csv')
    return df,rows


def main():
    args=arguments(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prompt=str(normalize_prompt_id(args.heldout_prompt)); out_root=Path(args.output_dir)
    test_path=Path(args.split_root)/f'heldout_{prompt}'/'test.tsv'
    if not test_path.is_file(): raise FileNotFoundError(test_path)
    test_df=pd.read_csv(test_path,sep='\t'); test_df['essay_set']=test_df.essay_set.map(normalize_prompt_id)
    if set(test_df.essay_set.astype(str))!={prompt}: raise ValueError('Test TSV includes other prompts')
    full_df=pd.read_csv(args.data_path,sep='\t')
    meta=load_prompt_meta(args.prompt_meta_json)
    if not get_score_level_rubric_items(meta,prompt,args.trait,args.score_rubric_text_field):
        raise ValueError('Missing prompt/trait score rubrics')
    selected=None if args.run_ids=='all' else set(ints(args.run_ids))
    strengths=[float(x) for x in args.mil_strengths.split(',')]
    all_metrics=[]; d3_rows=[]; stage_results={}
    run_dirs=sorted((Path(args.adapt_root)/f'heldout_{prompt}').glob('run_*'))
    schedule=[]
    for folder in run_dirs:
        m=re.match(r'run_(\d+)_B(\d+)_S(\d+)_A(\d+)',folder.name)
        if not m: continue
        rid,seed,split,adaptseed=map(int,m.groups())
        if selected is None or rid in selected: schedule.append((rid,seed,folder))
    if args.stages=='zero':
        schedule=[(None,s,None) for s in ints(args.base_seeds)]
    elif not schedule: raise FileNotFoundError('No matching adaptation run folders; use --stages zero for base-only diagnostics')
    for run_id,seed,run_folder in schedule:
        base_dir=Path(args.base_root)/f'base_prompt{prompt}'/f'seed_{seed}'/'best_checkpoint'
        if not (base_dir/'best_model.pt').exists():
            if args.strict_missing: raise FileNotFoundError(base_dir/'best_model.pt')
            print('SKIP missing base checkpoint:',base_dir,flush=True);continue
        print(f'RUN id={run_id} base={seed}',flush=True)
        model,traits,ckpt=load_base_model(str(base_dir),device)
        if traits!=[args.trait]: raise ValueError(f'Checkpoint trait mismatch: {traits}')
        ds,loader=load_dataset(args,base_dir,ckpt,test_df,meta,full_df)
        root=out_root/f'heldout_{prompt}'/(run_folder.name if run_folder else f'base_seed_{seed}')
        if args.stages in ('both','zero'):
            stage='zero_shot'; k=0
            for strength in strengths:
                dest=root/stage/f'mil_{strength:g}'
                d5_rubrics(model,ds,device,dest_mkdir(dest),args.trait)
                df,metric=run_pass(model,ds,loader,test_df,args,device,dest,stage,seed,run_id,k,strength,True)
                all_metrics+=metric
                if strength==strengths[0]: stage_results[(run_id,seed,k,'zero')]=df
            print('  zero-shot complete',flush=True)
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        if args.stages in ('both','adapted'):
            for k in ints(args.fewshot_sizes):
                p=run_folder/f'k_{k}'/'best_rubric_level_trainable.pt'
                if not p.is_file():
                    if args.strict_missing: raise FileNotFoundError(p)
                    print('SKIP missing adaptation:',p,flush=True);continue
                model,_,_=load_base_model(str(base_dir),device)
                state=torch.load(p,map_location='cpu')
                lcfg=state.get('lora_config',{})
                cfg=SimpleNamespace(lora_r=int(lcfg.get('r',8)),lora_alpha=int(lcfg.get('alpha',16)),
                                    lora_dropout=float(lcfg.get('dropout',0.1)),
                                    lora_target_modules=','.join(lcfg.get('target_modules',['query_proj','key_proj','value_proj'])),
                                    lora_bias=lcfg.get('bias','none'),use_rslora=bool(lcfg.get('use_rslora',False)),
                                    use_dora=bool(lcfg.get('use_dora',False)))
                model=apply_lora_to_essay_encoder(model,cfg).to(device)
                adapted=state['trainable_state_dict']
                current=model.state_dict()
                incompatible=[name for name,val in adapted.items() if name not in current or current[name].shape!=val.shape]
                if incompatible: raise ValueError(f'Adapted tensor mismatch: {incompatible[:10]}')
                if not any('lora_' in name for name in adapted): raise ValueError('Adapted checkpoint contains no essay LoRA weights')
                msg=model.load_state_dict(adapted,strict=False)
                if msg.unexpected_keys: raise ValueError(f'Unexpected adaptation keys: {msg.unexpected_keys}')
                for strength in strengths:
                    dest=root/f'k_{k}'/'adapted'/f'mil_{strength:g}'
                    d5_rubrics(model,ds,device,dest_mkdir(dest),args.trait)
                    df,metric=run_pass(model,ds,loader,test_df,args,device,dest,'adapted',seed,run_id,k,strength,True)
                    all_metrics+=metric
                    if strength==strengths[0] and args.stages=='both':
                        base_df=stage_results.get((run_id,seed,0,'zero'))
                        if base_df is not None:
                            paired=df.merge(base_df[['row_idx','regression','rubric_expected','rubric_argmax','gold']],on='row_idx',suffixes=('_adapt','_base'),validate='one_to_one')
                            for name in ['regression','rubric_expected','rubric_argmax']:
                                paired[f'delta_{name}']=paired[f'{name}_adapt']-paired[f'{name}_base']
                            paired.to_csv(dest/'d6_zero_vs_adapted_comparison.csv',index=False)
                            paired.groupby('gold_adapt')[[f'delta_{x}' for x in ['regression','rubric_expected','rubric_argmax']]].agg(['mean','count']).to_csv(dest/'d6_change_by_true_score.csv')
                print(f'  adapted k={k} complete',flush=True)
                del model,state;gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
    if not all_metrics: raise RuntimeError('No stage was evaluated. Check folders and args.')
    out_root.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame(all_metrics);summary.to_csv(out_root/'d1_all_run_metrics.csv',index=False)
    grouped=summary.groupby(['stage','fewshot_k','mil_strength','method']).agg(
        runs=('qwk','count'),mean_qwk=('qwk','mean'),sd_qwk=('qwk','std'),mean_raw_rmse=('raw_rmse','mean'),
        mean_bias=('bias','mean'),mean_exact_accuracy=('exact_accuracy','mean')).reset_index()
    grouped.to_csv(out_root/'d1_aggregated_metrics.csv',index=False)
    if len(strengths)>1:
        pivot=summary.pivot_table(index=['stage','base_seed','run_id','fewshot_k','method'],columns='mil_strength',values='qwk').reset_index()
        pivot.to_csv(out_root/'d3_mil_intervention_qwk_comparison.csv',index=False)
    print('DONE:',out_root.resolve(),flush=True)


def dest_mkdir(path):
    path.mkdir(parents=True,exist_ok=True)
    return path


if __name__=='__main__': main()
