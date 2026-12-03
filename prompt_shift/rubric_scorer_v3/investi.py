#!/usr/bin/env python3
"""TEST-ONLY analysis for shared rubric/evidence regression AES + LoRA.

Requires original base_aes.py, lora_adaptor.py and utils.py in their original
project layout. Never trains, adapts, or changes saved weights.
"""
import argparse
import contextlib
import html
import json
import math
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code_dir', default='rubric_scorer_v3', help='Directory containing original base_aes.py and lora_adaptor.py')
    p.add_argument('--data_path', required=True)
    p.add_argument('--split_root', default='target_splits_v3')
    p.add_argument('--base_root', default='outputs_rubric_scorer_v3')
    p.add_argument('--adapt_root', default='rubric_v3_r30/run_30_crossed')
    p.add_argument('--output_dir', default='rubric_representation_analysis')
    p.add_argument('--correct_rubric', required=True)
    p.add_argument('--swapped_rubric', required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--fewshot_sizes', default='8,16,32,64')
    p.add_argument('--run_ids', default='all', help='e.g. 1,2,26 or all')
    p.add_argument('--base_checkpoint_template', default='base_prompt{prompt}/seed_{base_seed}/best_checkpoint')
    p.add_argument('--test_file_template', default='heldout_{prompt}/test.tsv')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--sep', default='\t')
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--max_length', type=int, default=0, help='0 = base checkpoint length')
    p.add_argument('--rubric_max_length', type=int, default=0)
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--top_tokens', type=int, default=20)
    p.add_argument('--visualize_essays', type=int, default=5, help='First N essays per run; 0 disables HTML')
    p.add_argument('--max_visualized_runs', type=int, default=1, help='Per k and prompt; 0 = all runs')
    p.add_argument('--include_source_excerpt', action='store_true')
    p.add_argument('--source_excerpt_chars', type=int, default=1200)
    p.add_argument('--exclude_prompt_id_in_essay_encoder', action='store_true')
    p.add_argument('--strict', action='store_true', help='Fail instead of skipping missing run checkpoint')
    return p.parse_args()


def parse_nums(s):
    return None if str(s).lower()=='all' else [int(x) for x in str(s).split(',') if x.strip()]


def dump_csv(rows,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    if rows: pd.DataFrame(rows).to_csv(path,index=False)


def cosine(x,y):
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    nx=np.linalg.norm(x); ny=np.linalg.norm(y)
    return float(np.dot(x,y)/(nx*ny)) if nx>1e-12 and ny>1e-12 else float('nan')


def mean_or_nan(a):
    a=np.asarray(a,dtype=float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float('nan')


def load_json(path):
    with open(path,encoding='utf8') as f: return json.load(f)


def safely_load(path):
    # Checkpoints are trusted files produced by the user's own training pipeline.
    return torch.load(path,map_location='cpu',weights_only=False)


def load_run_schedule(adapt_root,prompt):
    path=Path(adapt_root)/f'heldout_{prompt}'/'run_schedule_30.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing training run schedule {path}. Run adaptation first.')
    return pd.read_csv(path).to_dict('records')


def attach_analysis_hooks(model):
    """Observe cross attention and pre-regression vectors, without changing math."""
    record={}
    orig=model.cross_attention.forward
    def patched(self,*args,**kwargs):
        kwargs=dict(kwargs)
        kwargs['need_weights']=True
        kwargs['average_attn_weights']=False
        value,weights=orig(*args,**kwargs)
        record['attention']=weights.detach()
        return value,weights
    model.cross_attention.forward=types.MethodType(patched,model.cross_attention)
    def reg_hook(module,args):
        record['trait_features']=args[0].detach()
    handle=model.regression_mlp.register_forward_pre_hook(reg_hook)
    return record,handle,orig


def remove_hooks(model,handle,orig):
    handle.remove()
    model.cross_attention.forward=orig


def get_input(b,device):
    return dict(input_ids=b['input_ids'].to(device),attention_mask=b['attention_mask'].to(device),
                score_rubric_input_ids=b['score_rubric_input_ids'].to(device),
                score_rubric_attention_mask=b['score_rubric_attention_mask'].to(device),
                candidate_mask=b['candidate_mask'].to(device),
                candidate_values_norm=b['candidate_values_norm'].to(device),return_alignment=True)


def predict_condition(model,b,device,record):
    record.clear()
    with torch.inference_mode():
        out=model(**get_input(b,device))
    # Inference mode returns tensors whose data can still be copied to CPU.
    result={key:value.detach().float().cpu().numpy().copy()
            for key,value in out.items() if key in ('preds','level_weights','rubric_vec','evidence_vec')}
    result['trait_features']=record['trait_features'].float().cpu().numpy().copy()
    result['attention']=record['attention'].float().cpu().numpy().copy()
    return result


def essay_positions(tokenizer,prompt_text,essay_text,max_length,expected_ids):
    """Use RoBERTa pair sequence IDs to exclude prompt and special tokens."""
    enc=tokenizer(prompt_text,essay_text,truncation=True,padding='max_length',
                  max_length=max_length,return_offsets_mapping=True)
    if list(enc['input_ids']) != list(expected_ids):
        raise ValueError('Essay tokenization differs from dataset! Check correct-rubric prompt metadata and configuration.')
    seq=enc.sequence_ids()
    pos=[i for i,s in enumerate(seq) if s==1 and enc['attention_mask'][i]>0]
    offsets=enc['offset_mapping']
    return pos,offsets


def attn_token_scores(result,i,t,weights,valid_candidates,essay_pos):
    # attention [B, heads, T*C, S], aggregate heads and learned levels.
    a=result['attention'][i].mean(axis=0).reshape(result['evidence_vec'].shape[1],
                      result['evidence_vec'].shape[2],-1)[t]
    probs=np.array(weights,dtype=float)*np.array(valid_candidates,dtype=float)
    if probs.sum()==0: return np.zeros(len(essay_pos))
    probs=probs/probs.sum()
    tok=(a*probs[:,None]).sum(axis=0)
    tok=np.maximum(tok[np.asarray(essay_pos,dtype=int)],0)
    return tok/(tok.sum()+1e-12)


def heatmap_html(essay_text,offsets,pos,scores,title):
    # Character-level averaging avoids displaying RoBERTa BPE artifacts.
    char_scores=np.zeros(len(essay_text)); char_n=np.zeros(len(essay_text))
    for p,s in zip(pos,scores):
        a,b=map(int,offsets[p]); a=max(0,a); b=min(len(essay_text),b)
        if b>a:
            char_scores[a:b]+=float(s); char_n[a:b]+=1
    char_scores=np.divide(char_scores,char_n,out=np.zeros_like(char_scores),where=char_n>0)
    positive=char_scores[char_scores>0]
    scale=np.quantile(positive,.95) if len(positive) else 1
    scale=max(float(scale),1e-12)
    chunks=[]; prev=None; text_buffer=[]
    def flush():
        if text_buffer:
            chunks.append(f'<span style="background:rgba(245,158,11,{prev:.3f})">'+html.escape(''.join(text_buffer))+'</span>')
            text_buffer.clear()
    for char,score in zip(essay_text,char_scores):
        intensity=round(min(.85,max(0,float(score/scale)*.72)),2)
        if intensity!=prev: flush();prev=intensity
        text_buffer.append(char)
    flush()
    return '<h3>'+html.escape(title)+'</h3><div class="essay">'+''.join(chunks)+'</div>'


def compute_metrics(detail):
    df=pd.DataFrame(detail)
    if df.empty:return [],[]
    summary=[]; repeats=[]
    grouping=['heldout_prompt','fewshot_k','run_id','condition','trait']
    for key,g in df.groupby(grouping,dropna=False):
        gold=g.gold.to_numpy(float); pred=g.pred_score.to_numpy(float)
        err=pred-gold; bad=np.abs(err)>1e-6
        norm_err=g.raw_pred_score.to_numpy(float)-gold
        qwk=float('nan')
        if len(gold)>1 and len(set(gold))>1:
            with contextlib.suppress(Exception): qwk=float(cohen_kappa_score(gold,pred,weights='quadratic'))
        row=dict(zip(grouping,key));row.update(n=len(g),n_wrong=int(bad.sum()),accuracy=float((~bad).mean()),
            wrong_rate=float(bad.mean()),mean_abs_error=float(np.abs(err).mean()),
            mean_abs_error_wrong=mean_or_nan(np.abs(err[bad])),median_abs_error_wrong=float(np.median(np.abs(err[bad]))) if bad.any() else float('nan'),
            max_abs_error=float(np.abs(err).max()),mean_signed_error=float(err.mean()),
            mean_continuous_abs_error=float(np.abs(norm_err).mean()),qwk=qwk,
            n_under=int((err<0).sum()),n_over=int((err>0).sum()))
        for d in [1,2,3,4,5]:row[f'n_wrong_by_{d}']=int(np.isclose(np.abs(err),d).sum())
        repeats.append(row)
    # Aggregate per-run metrics equally, rather than treating repeated essays as independent.
    rdf=pd.DataFrame(repeats)
    for key,g in rdf.groupby(['heldout_prompt','fewshot_k','condition','trait']):
        row=dict(zip(['heldout_prompt','fewshot_k','condition','trait'],key));row['num_runs']=int(g.run_id.nunique())
        for col in ['accuracy','wrong_rate','mean_abs_error','mean_abs_error_wrong','mean_continuous_abs_error','qwk']:
            vals=g[col].dropna().to_numpy(float)
            row['mean_'+col]=mean_or_nan(vals)
            row['sd_'+col]=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')
        row['mean_n_wrong']=float(g.n_wrong.mean());summary.append(row)
    return repeats,summary


def main():
    a=args_parser()
    code_dir=str(Path(a.code_dir).resolve());sys.path.insert(0,code_dir)
    # Must import exact original model class and LoRA helpers (no architecture edits).
    from base_aes import RubricLevelAESDataset,load_prompt_meta,build_essay_prompt_encoder_text
    from lora_adaptor import load_base_model,apply_lora_to_essay_encoder
    from utils import build_prompt_text_map,build_score_ranges_from_hardcoded,build_global_trait_fallback,round_to_step,get_range_for_trait,normalize_prompt_id
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    outdir=Path(a.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    full_df=pd.read_csv(a.data_path,sep=a.sep.replace('\\t','\t'))
    full_df[a.prompt_col]=full_df[a.prompt_col].map(normalize_prompt_id)
    correct_meta=load_prompt_meta(a.correct_rubric);swapped_meta=load_prompt_meta(a.swapped_rubric)
    score_ranges=build_score_ranges_from_hardcoded()
    prompt_text_map=build_prompt_text_map()
    from utils import TRAIT_COLUMNS
    fallback=build_global_trait_fallback(full_df,TRAIT_COLUMNS)
    ids=set(parse_nums(a.run_ids) or []) if parse_nums(a.run_ids) is not None else None
    details=[];reps=[];token_rows=[];job_logs=[]
    viz_count={}
    for prompt in [normalize_prompt_id(v.strip()) for v in a.heldout_prompts.split(',') if v.strip()]:
        test_path=Path(a.split_root)/a.test_file_template.format(prompt=prompt)
        test_df=pd.read_csv(test_path,sep='\t').reset_index(drop=True)
        test_df[a.prompt_col]=test_df[a.prompt_col].map(normalize_prompt_id)
        if not (test_df[a.prompt_col]==prompt).all(): raise ValueError('Test TSV contains other prompts')
        for run in load_run_schedule(a.adapt_root,prompt):
            run_id=int(run['run_id'])
            if ids is not None and run_id not in ids:continue
            base_seed=int(run['base_seed']);run_name=str(run['run_name'])
            for k in parse_nums(a.fewshot_sizes):
                adapted=Path(a.adapt_root)/f'heldout_{prompt}'/run_name/f'k_{k}'
                trained=adapted/'best_rubric_level_trainable.pt'
                if not trained.is_file():
                    msg=f'Missing adapted weights: {trained}'
                    if a.strict:raise FileNotFoundError(msg)
                    print('SKIP',msg,flush=True);continue
                base_dir=Path(a.base_root)/a.base_checkpoint_template.format(prompt=prompt,base_seed=base_seed)
                if not (base_dir/'best_model.pt').exists():raise FileNotFoundError(base_dir/'best_model.pt')
                config=load_json(adapted/'run_config.json')
                base_ck=safely_load(base_dir/'best_model.pt')
                trait_cols=list(base_ck['trait_cols'])
                tokenizer=AutoTokenizer.from_pretrained(str(base_dir),use_fast=True)
                rpath=base_dir/'rubric_tokenizer'
                rubric_tokenizer=AutoTokenizer.from_pretrained(str(rpath) if rpath.is_dir() else base_ck['rubric_model_name'],use_fast=True)
                maxlen=a.max_length or int(base_ck.get('max_length',480))
                rubmax=a.rubric_max_length or int(base_ck.get('rubric_max_length',256))
                if bool(config.get('freeze_alignment_modules',False)) not in (True,False):
                    raise ValueError('Invalid run config')
                kwargs=dict(essay_tokenizer=tokenizer,rubric_tokenizer=rubric_tokenizer,trait_cols=trait_cols,
                  prompt_col=a.prompt_col,text_col=a.text_col,prompt_text_map=prompt_text_map,
                  score_ranges=score_ranges,global_trait_fallback=fallback,max_length=maxlen,
                  rubric_max_length=rubmax,score_rubric_text_field=a.score_rubric_text_field,
                  include_source_excerpt=a.include_source_excerpt,source_excerpt_chars=a.source_excerpt_chars,
                  include_prompt_id_in_essay_encoder=not a.exclude_prompt_id_in_essay_encoder)
                correct_ds=RubricLevelAESDataset(test_df,prompt_meta=correct_meta,**kwargs)
                switched_ds=RubricLevelAESDataset(test_df,prompt_meta=swapped_meta,**kwargs)
                # Use IDENTICAL essay tokens in both conditions. Only rubric bank is swapped.
                # Rubric-level candidate counts can differ, so compare on shared score labels.
                if correct_ds.max_candidates!=switched_ds.max_candidates:
                    raise ValueError(f'Candidate slots differ for prompt {prompt}: {correct_ds.max_candidates} vs {switched_ds.max_candidates}')
                for tr in trait_cols:
                    ca=[s for s,_ in correct_ds.rubric_items[prompt][tr]]
                    sa=[s for s,_ in switched_ds.rubric_items[prompt][tr]]
                    if ca!=sa:raise ValueError(f'Score labels/order differ for {tr}: {ca} vs {sa}. Cannot compare by slot safely.')
                model,loaded_traits,_=load_base_model(str(base_dir),device)
                if loaded_traits!=trait_cols:raise ValueError('Trait order mismatch')
                # Reconstruct exact LoRA structure from the SAVED config.
                lora=safely_load(trained)
                lc=lora.get('lora_config') or {}
                from types import SimpleNamespace
                lo=SimpleNamespace(lora_r=int(lc.get('r',config['lora_r'])),
                    lora_alpha=int(lc.get('alpha',config['lora_alpha'])),
                    lora_dropout=float(lc.get('dropout',config['lora_dropout'])),
                    lora_target_modules=','.join(lc.get('target_modules',config['lora_target_modules'])),
                    lora_bias=lc.get('bias','none'),use_rslora=bool(lc.get('use_rslora',False)),
                    use_dora=bool(lc.get('use_dora',False)))
                model=apply_lora_to_essay_encoder(model,lo).to(device)
                state=lora['trainable_state_dict']
                target=model.state_dict()
                unexpected=set(state)-set(target)
                mismatches=[x for x in state if x in target and target[x].shape!=state[x].shape]
                if unexpected or mismatches:raise RuntimeError(f'Incompatible adapted checkpoint keys: unexpected={list(unexpected)[:8]}, shapes={mismatches[:8]}')
                if not any('lora_' in x for x in state):raise RuntimeError('Adapted checkpoint contains no LoRA weights')
                missing,unexpected=model.load_state_dict(state,strict=False)
                if unexpected:raise RuntimeError(f'Unexpected weights: {unexpected}')
                model.eval()
                record,handle,original=attach_analysis_hooks(model)
                loader=DataLoader(correct_ds,batch_size=a.batch_size,shuffle=False,num_workers=0)
                viz_key=(prompt,k); viz_count.setdefault(viz_key,0)
                do_viz=(a.visualize_essays>0 and (a.max_visualized_runs==0 or viz_count[viz_key]<a.max_visualized_runs))
                if do_viz:viz_count[viz_key]+=1
                html_parts=['<html><head><meta charset="utf-8"><style>body{font-family:Arial,sans-serif;max-width:1100px;margin:35px auto;color:#222} .essay{line-height:1.8;white-space:pre-wrap;padding:18px;border:1px solid #ddd;border-radius:8px}hr{margin:35px 0}h3{margin-bottom:6px}</style></head><body>',
                    f'<h1>Rubric attention: prompt {html.escape(prompt)}, k={k}, run {run_id}</h1><p>Colour intensity shows cross-attention mass averaged over heads and combined with learned level aggregation weights. It is NOT proof of causal evidence.</p>']
                processed=0
                try:
                    for batch in loader:
                        bsize=len(batch['idx'])
                        switched={key:(value.clone() if torch.is_tensor(value) else value) for key,value in batch.items()}
                        for q,index in enumerate(batch['idx'].tolist()):
                            item=switched_ds[int(index)]
                            for field in ['score_rubric_input_ids','score_rubric_attention_mask','candidate_mask','candidate_values_norm']:
                                switched[field][q]=item[field]
                        good=predict_condition(model,batch,device,record)
                        bad=predict_condition(model,switched,device,record)
                        for i,index in enumerate(batch['idx'].tolist()):
                            row=test_df.iloc[index];essay_id=row.get(a.id_col,index)
                            essay_text=str(row[a.text_col])
                            prompt_txt=build_essay_prompt_encoder_text(correct_meta,prompt,prompt_text_map,
                                include_prompt_id=not a.exclude_prompt_id_in_essay_encoder)
                            positions,offsets=essay_positions(tokenizer,prompt_txt,essay_text,maxlen,batch['input_ids'][i].tolist())
                            for ti,trait in enumerate(trait_cols):
                                if float(batch['label_mask'][i,ti])<.5:continue
                                gold=float(row[trait]);rng=get_range_for_trait(score_ranges,prompt,trait,fallback)
                                mn,mx=float(rng['min']),float(rng['max'])
                                can=correct_ds.prompt_rubric_cache[prompt]['candidate_mask'][ti].numpy().astype(bool)
                                wg=good['level_weights'][i,ti];wb=bad['level_weights'][i,ti]
                                # Score-level representation similarities, aggregated over levels.
                                level_cos_e=[];level_cos_r=[]
                                for ci in np.where(can)[0]:
                                    level_cos_e.append(cosine(good['evidence_vec'][i,ti,ci],bad['evidence_vec'][i,ti,ci]))
                                    level_cos_r.append(cosine(good['rubric_vec'][i,ti,ci],bad['rubric_vec'][i,ti,ci]))
                                eg=np.sum(good['evidence_vec'][i,ti]*wg[:,None],axis=0)
                                eb=np.sum(bad['evidence_vec'][i,ti]*wb[:,None],axis=0)
                                ctrait=cosine(good['trait_features'][i,ti],bad['trait_features'][i,ti])
                                pg=float(good['preds'][i,ti]);pb=float(bad['preds'][i,ti])
                                pred_g=float(np.clip(round_to_step(mn+pg*(mx-mn),a.round_step),mn,mx))
                                pred_b=float(np.clip(round_to_step(mn+pb*(mx-mn),a.round_step),mn,mx))
                                meta=dict(heldout_prompt=prompt,fewshot_k=k,run_id=run_id,run_name=run_name,
                                    base_seed=base_seed,split_seed=int(run['split_seed']),adaptation_seed=int(run['adaptation_seed']),
                                    essay_id=essay_id,row_idx=index,trait=trait)
                                reps.append({**meta,'rubric_cosine_mean_level':mean_or_nan(level_cos_r),
                                    'evidence_cosine_mean_level':mean_or_nan(level_cos_e),
                                    'evidence_cosine_weighted':cosine(eg,eb),
                                    'trait_feature_cosine':ctrait,
                                    'rubric_distance_mean_level':1-mean_or_nan(level_cos_r),
                                    'evidence_distance_mean_level':1-mean_or_nan(level_cos_e),
                                    'trait_feature_distance':1-ctrait,
                                    'prediction_change_continuous':float((pb-pg)*(mx-mn)),
                                    'prediction_change_abs':abs(float((pb-pg)*(mx-mn))),
                                    'prediction_change_rounded':pred_b-pred_g,
                                    'correct_level_weights':json.dumps(wg[can].tolist()),
                                    'swapped_level_weights':json.dumps(wb[can].tolist())})
                                for cond,res,pred in [('correct',good,pred_g),('swapped',bad,pred_b)]:
                                    raw=mn+float(res['preds'][i,ti])*(mx-mn)
                                    error=pred-gold
                                    details.append({**meta,'condition':cond,'gold':gold,'pred_score':pred,
                                        'raw_pred_score':raw,'signed_error':error,'absolute_error':abs(error),
                                        'is_wrong':int(abs(error)>1e-6),
                                        'direction':'over' if error>0 else ('under' if error<0 else 'correct')})
                                    sc=attn_token_scores(res,i,ti,res['level_weights'][i,ti],can,positions)
                                    top=np.argsort(-sc)[:min(len(sc),a.top_tokens)]
                                    topwords=[]
                                    for ix in top:
                                        offset=offsets[positions[ix]]
                                        word=essay_text[int(offset[0]):int(offset[1])]
                                        topwords.append({'token':word,'weight':round(float(sc[ix]),6)})
                                    token_rows.append({**meta,'condition':cond,'top_essay_tokens':json.dumps(topwords,ensure_ascii=False),
                                                       'essay_token_attention_mass':float(res['attention'][i].mean(axis=0).reshape(len(trait_cols),-1,res['attention'].shape[-1])[ti][:,positions].sum(axis=1).mean()) if positions else 0.0})
                                    if do_viz and processed+i<a.visualize_essays:
                                        title=f'Essay {essay_id} | {trait} | {cond} | gold {gold:g}, pred {pred:g}'
                                        html_parts.append(heatmap_html(essay_text,offsets,positions,sc,title))
                            if do_viz and processed+i<a.visualize_essays:html_parts.append('<hr>')
                        processed+=bsize
                finally:
                    remove_hooks(model,handle,original)
                    del model
                    if torch.cuda.is_available():torch.cuda.empty_cache()
                if do_viz:
                    html_parts.append('</body></html>')
                    visfile=outdir/'attention_html'/f'prompt_{prompt}_k_{k}_run_{run_id:02d}.html'
                    visfile.parent.mkdir(parents=True,exist_ok=True)
                    visfile.write_text('\n'.join(html_parts),encoding='utf8')
                job_logs.append(dict(prompt=prompt,k=k,run_id=run_id,rows=processed,checkpoint=str(trained)))
                print(f'Completed prompt={prompt} k={k} run={run_id} essays={processed}',flush=True)
                # Flush incrementally; long experiments survive interruptions.
                dump_csv(details,outdir/'prediction_details.csv')
                dump_csv(reps,outdir/'representation_similarity_by_essay.csv')
                dump_csv(token_rows,outdir/'top_attention_tokens.csv')
                dump_csv(job_logs,outdir/'completed_jobs.csv')
    repeat,overall=compute_metrics(details)
    dump_csv(repeat,outdir/'prediction_errors_by_run_trait.csv')
    dump_csv(overall,outdir/'prediction_errors_by_k_trait.csv')
    if reps:
        rdf=pd.DataFrame(reps)
        summary=[]
        for key,g in rdf.groupby(['heldout_prompt','fewshot_k','trait']):
            row=dict(zip(['heldout_prompt','fewshot_k','trait'],key));row['n_essay_run_pairs']=len(g)
            row['num_runs']=g.run_id.nunique()
            for col in ['rubric_cosine_mean_level','evidence_cosine_mean_level','evidence_cosine_weighted',
                'trait_feature_cosine','prediction_change_abs','prediction_change_rounded']:
                row['mean_'+col]=mean_or_nan(g[col])
            summary.append(row)
        dump_csv(summary,outdir/'representation_similarity_by_k_trait.csv')
    (outdir/'README.txt').write_text('''TEST-ONLY AES rubric investigation\n\n'
'prediction_details.csv: per-run per-essay per-trait correct and swapped score, gold, signed/absolute error.\n'
'prediction_errors_by_run_trait.csv: error severity and QWK per condition/trait/run.\n'
'prediction_errors_by_k_trait.csv: arithmetic mean and sample SD of per-run statistics; repeated essays are not treated as independent runs.\n'
'representation_similarity_by_essay.csv: level-wise cosine and pooled evidence/trait-feature cosine, plus prediction changes.\n'
'representation_similarity_by_k_trait.csv: descriptive averages over essay-run pairs.\n'
'attention_html/: attention visualization for both rubric conditions for each trait (selected essays/runs).\n'
'attention is NOT a causal explanation and level_weights are NOT class probabilities.\n'
'Only matched score-label positions are compared. No optimizer or backward pass is invoked.\n'''.replace("'\n'",''),encoding='utf8')
    print('Analysis complete:',outdir.resolve())

if __name__=='__main__':main()
