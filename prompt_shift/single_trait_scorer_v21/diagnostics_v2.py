#!/usr/bin/env python3
"""TEST-ONLY V21 diagnostics: D1/D2 prototype alignment + pooling interventions.

Reads existing V21 base checkpoints and saved LoRA trainable checkpoint. No
optimizer, backward, training or target test labels enter inference/pooling.
D1 test gold-conditioned evidence is an ORACLE diagnostic, not an inference path.
D2 uses the real gold-independent learned-pooled regression representation.

Place beside V21 base_aes.py, lora_adaptor.py and diagnostics.py. This script
loads source_train.tsv for 0-shot references and target fewshot_K.tsv for K>0.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import cohen_kappa_score, mean_squared_error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from utils import (normalize_prompt_id, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   get_range_for_trait, denormalize_score, round_to_step)
from base_aes import make_dataset
from lora_adaptor import (read_tsv, data_config, load_ckpt, create_model,
                          attach_lora, schedule_30, checkpoint_path)

ONLY_SHOTS = (0, 8, 64)
FEATURES = ('D1_gold_conditioned', 'D2_regression_pooled')
MODES = ('learned', 'uniform', 'matching')


def parse_args():
    p = argparse.ArgumentParser(description='V21 TEST-ONLY D1/D2 prototypes and pooling interventions')
    for name in ('data_path', 'split_root', 'base_root', 'adapt_root', 'prompt_meta_json', 'output_root'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--trait', default='organization')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--seeds', default='12,22,32,42,52')
    p.add_argument('--seed', type=int, default=1001)
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--base_ckpt_prefix', default='base_prompt')
    p.add_argument('--base_checkpoint_template', default='{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--strict_seed_match', action='store_true')
    p.add_argument('--score_rubric_text_field', default='cross_attention_score_texts')
    p.add_argument('--sep', default='\t')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=1)
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--shots', default='0,8,64', help='Only 0,8,64 permitted')
    p.add_argument('--run_ids', default='', help='Optional comma-separated run numbers; zero-shot bases still evaluated')
    p.add_argument('--zero_reference_per_level', type=int, default=32,
                   help='Cap balanced SOURCE train references per normalized target-score bin for 0-shot; 0=all')
    p.add_argument('--max_test_essays', type=int, default=0, help='For smoke tests only; 0=all')
    p.add_argument('--skip_existing', action='store_true')
    p.add_argument('--fail_on_missing_checkpoint', action='store_true')
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_bias', default='none')
    return p.parse_args()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def clean_float(x):
    return float(x) if np.isfinite(x) else None


def metric_scores(gold, pred, round_step=1.0):
    gold = np.asarray(gold, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if not len(gold):
        return dict(n=0, qwk=None, rmse=None, raw_rmse=None, mae=None, within_1=None, bias=None)
    rounded = np.array([round_to_step(float(v), round_step) for v in pred])
    rounded_gold = np.array([round_to_step(float(v), round_step) for v in gold])
    try:
        qwk = float(cohen_kappa_score(rounded_gold, rounded, weights='quadratic'))
    except ValueError:
        qwk = float('nan')
    return dict(n=int(len(gold)), qwk=clean_float(qwk),
                rmse=clean_float(math.sqrt(mean_squared_error(rounded_gold, rounded))),
                raw_rmse=clean_float(math.sqrt(mean_squared_error(gold, pred))),
                mae=clean_float(np.mean(np.abs(rounded_gold-rounded))),
                within_1=clean_float(np.mean(np.abs(rounded_gold-rounded) <= 1.000001)),
                bias=clean_float(np.mean(pred-gold)))


def infer_representations(model, loader, ds, device, ranges, fallback, limit=0, round_step=1.0):
    """One shared inference pass produces features and 3 counterfactual scores."""
    model.eval()
    output=[]
    with torch.inference_mode():
        for raw in loader:
            if limit and len(output)>=limit:
                break
            batch={k:(v.to(device) if torch.is_tensor(v) else v) for k,v in raw.items()}
            out=model(batch['input_ids'], batch['attention_mask'],
                      candidate_mask=batch['candidate_mask'],
                      candidate_values_norm=batch['candidate_values_norm'],
                      essay_segment_mask=batch['essay_segment_mask'],
                      rubric_segment_mask=batch['rubric_segment_mask'],
                      return_alignment=True)
            z=out['evidence_level_representations'].float()
            valid=batch['candidate_mask'][:,0,:].bool()
            p=out['matching_probs'][:,0,:].float()
            a=out['level_weights'][:,0,:].float()
            u=valid.float()/valid.sum(1,keepdim=True).clamp_min(1)
            learned=out['preds'][:,0].float()
            scores={
                'learned':learned,
                'uniform':torch.sigmoid(model.regression_head((u.unsqueeze(-1)*z).sum(1)).float())[:,0],
                'matching':torch.sigmoid(model.regression_head((p.unsqueeze(-1)*z).sum(1)).float())[:,0]
            }
            # The original output is required to match re-evaluation through the regression head.
            direct=torch.sigmoid(model.regression_head((a.unsqueeze(-1)*z).sum(1)).float())[:,0]
            if not torch.allclose(learned, direct, atol=2e-5, rtol=2e-5):
                raise RuntimeError('V21 learned pooling prediction mismatch; check model implementation')
            for i in range(len(raw['idx'])):
                if limit and len(output)>=limit:
                    break
                if float(raw['label_mask'][i,0])<.5:
                    continue
                idx=int(raw['idx'][i]); pid=ds.prompt_ids[idx]
                n=int(valid[i].sum())
                gold_norm=float(batch['labels'][i,0])
                rng=get_range_for_trait(ranges,pid,ds.trait,fallback)
                lo,hi=float(rng['min']),float(rng['max'])
                t=batch['soft_targets'][i,0,:n].float()
                zl=z[i,:n]
                oracle=(t.unsqueeze(-1)*zl).sum(0)
                pooled=(a[i,:n].unsqueeze(-1)*zl).sum(0)
                record=dict(idx=idx, prompt=pid, gold_norm=gold_norm,
                            gold_score=float(denormalize_score(gold_norm,lo,hi)),
                            score_range=(lo,hi),
                            gold_class=int(torch.argmin(torch.abs(batch['candidate_values_norm'][i,0,:n]-gold_norm)).item()),
                            # For D1/D2 prototype target bins use target normalized candidate positions.
                            gold_conditioned=oracle.detach().cpu().numpy(),
                            regression_pooled=pooled.detach().cpu().numpy(),
                            match_expected_norm=float((p[i,:n]*batch['candidate_values_norm'][i,0,:n]).sum()),
                            predictions={mode:float(denormalize_score(float(tensor[i]),lo,hi)) for mode,tensor in scores.items()},
                            level_count=n, matching_probability=p[i,:n].cpu().numpy(),
                            pooling_weight=a[i,:n].cpu().numpy())
                output.append(record)
    return output


def nearest_target_bin(norm, target_positions):
    return int(np.argmin(np.abs(np.asarray(target_positions,float)-float(norm))))


def source_reference_subset(df, args, ranges, fallback, target_positions):
    """Select source TRAIN references only; balanced in target normalized score bins."""
    if args.zero_reference_per_level == 0:
        return df.reset_index(drop=True)
    buckets=defaultdict(list)
    for i,row in df.iterrows():
        pid=normalize_prompt_id(row[args.prompt_col]); score=float(row[args.trait])
        lohi=get_range_for_trait(ranges,pid,args.trait,fallback)
        lo,hi=float(lohi['min']),float(lohi['max'])
        if hi<=lo:continue
        norm=(score-lo)/(hi-lo)
        k=nearest_target_bin(norm,target_positions)
        buckets[k].append(i)
    rng=np.random.RandomState(20261113)
    selected=[]
    for k,vals in buckets.items():
        vals=np.asarray(vals, dtype=int)
        if len(vals)>args.zero_reference_per_level:
            vals=rng.choice(vals,args.zero_reference_per_level,replace=False)
        selected.extend(vals.tolist())
    return df.loc[sorted(selected)].reset_index(drop=True)


def prototype_metrics(refs, tests, feature, target_positions, meta):
    """Prototype vectors are fitted from TRAIN references only; test gold used only for reporting.

    D1 is oracle gold-conditioned *both in references and test*, so it's diagnostic
    and must not be presented as an inference-time classifier.
    """
    key='gold_conditioned' if feature=='D1_gold_conditioned' else 'regression_pooled'
    target_positions=np.asarray(target_positions,dtype=float)
    buckets=defaultdict(list)
    for r in refs:
        k=nearest_target_bin(r['gold_norm'],target_positions)
        buckets[k].append(r[key])
    protos={k:np.mean(np.stack(v),axis=0).astype(np.float64) for k,v in buckets.items() if v}
    counts={k:len(v) for k,v in buckets.items()}
    if not protos:
        raise ValueError('No reference prototypes available')
    details=[]
    summary=[]
    correct=[]; margins=[]; abs_errors=[]; covered=[]; valid=[]
    for row in tests:
        target_class=nearest_target_bin(row['gold_norm'],target_positions)
        v=np.asarray(row[key],dtype=np.float64)
        sim={k:float(np.dot(v,proto)/(max(np.linalg.norm(v)*np.linalg.norm(proto),1e-12)))
             for k,proto in protos.items()}
        closest=max(sim,key=sim.get)
        supported=target_class in protos
        margin=(sim[target_class]-max(x for k,x in sim.items() if k!=target_class)
                if supported and len(sim)>1 else float('nan'))
        supported_sim=sim.get(target_class,float('nan'))
        # Score-distance is calculated in target normalized candidate-score space.
        gap=abs(float(target_positions[closest]-row['gold_norm']))
        closest_gap=abs(closest-target_class)
        base=dict(**meta, essay_idx=row['idx'], feature=feature,
                  gold_score=row['gold_score'], gold_norm=row['gold_norm'],
                  gold_class=target_class, gold_class_available=int(supported),
                  nearest_class=closest, nearest_class_norm=float(target_positions[closest]),
                  nearest_cosine=sim[closest], same_gold_cosine=clean_float(supported_sim),
                  gold_minus_best_wrong_margin=clean_float(margin),
                  closest_class_gap=closest_gap,
                  within_one_level=int(closest_gap<=1), normalized_score_error=gap)
        summary.append(base)
        valid.append(int(supported))
        covered.append(int(supported and closest==target_class))
        if supported:
            correct.append(int(closest==target_class))
            margins.append(margin)
        abs_errors.append(gap)
        for c,s in sorted(sim.items()):
            details.append(dict(**meta, essay_idx=row['idx'], feature=feature,
                                gold_class=target_class, reference_class=c,
                                reference_n=counts[c], reference_class_norm=float(target_positions[c]),
                                class_gap=abs(c-target_class), cosine=s,
                                is_correct_class=int(c==target_class)))
    n_support=int(sum(valid))
    metrics=dict(**meta, feature=feature, n_reference=len(refs),
                 n_reference_classes=len(protos), reference_class_counts=json.dumps(counts,sort_keys=True),
                 n_test=len(tests), n_test_with_available_gold_class=n_support,
                 coverage=float(np.mean(valid)) if valid else None,
                 nearest_accuracy_on_covered=float(np.mean(correct)) if correct else None,
                 nearest_accuracy_all_test=float(np.mean(covered)) if valid else None,
                 within_one_class=float(np.mean([x['within_one_level'] for x in summary])) if summary else None,
                 same_gold_cosine_mean=clean_float(np.nanmean([x['same_gold_cosine'] for x in summary if x['same_gold_cosine'] is not None])) if n_support else None,
                 gold_vs_wrong_margin_mean=clean_float(np.nanmean(margins)) if margins and np.isfinite(margins).any() else None,
                 normalized_score_mae=float(np.mean(abs_errors)) if abs_errors else None)
    return pd.DataFrame(summary),pd.DataFrame(details),metrics


def analyze_pooling(tests, meta, round_step):
    rows=[];metrics=[]
    for r in tests:
        row={**meta,'essay_idx':r['idx'],'gold_norm':r['gold_norm'],'gold_score':r['gold_score'],
             'matching_expected_norm':r['match_expected_norm']}
        lo,hi=r['score_range']
        row['matching_expected_score']=float(denormalize_score(r['match_expected_norm'],lo,hi))
        for mode in MODES:
            val=r['predictions'][mode]
            row[mode+'_raw_score']=val
            row[mode+'_rounded_score']=float(round_to_step(val,round_step))
        rows.append(row)
    for mode in MODES+('matching_expected',):
        preds=[r['predictions'][mode] if mode in MODES else float(denormalize_score(r['match_expected_norm'],*r['score_range'])) for r in tests]
        met=metric_scores([r['gold_score'] for r in tests],preds,round_step)
        metrics.append({**meta,'mode':mode,**met})
    learned=[r['predictions']['learned'] for r in tests]
    for mode in ('uniform','matching'):
        diff=np.array([r['predictions'][mode] for r in tests])-np.array(learned)
        for m in metrics:
            if m['mode']==mode:
                m['raw_prediction_change_mae_vs_learned']=float(np.mean(np.abs(diff)))
                m['raw_prediction_change_mean_vs_learned']=float(np.mean(diff))
    return pd.DataFrame(rows),pd.DataFrame(metrics)


def build_loader(df, tok, data_opts, args, meta, ranges, fallback, prompts, device):
    ds=make_dataset(df,tok,[args.trait],data_opts,prompts,ranges,fallback,meta)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=False,
                      num_workers=args.num_workers,pin_memory=(device.type=='cuda'))
    return ds,loader


def load_adapted_weights(model, ckpt_file):
    obj=torch.load(ckpt_file,map_location='cpu',weights_only=False)
    state=obj.get('trainable_state_dict')
    if not isinstance(state,dict) or not state:
        raise ValueError(f'No trainable_state_dict in {ckpt_file}')
    actual=model.state_dict()
    missing_keys=set(state)-set(actual)
    if missing_keys:
        raise ValueError(f'Adapter state keys absent in reconstructed model: {list(missing_keys)[:10]}')
    bad_shapes=[k for k,v in state.items() if actual[k].shape != v.shape]
    if bad_shapes:
        raise ValueError(f'Adapter parameter shapes differ: {bad_shapes[:10]}')
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys:
        raise ValueError(f'Unexpected keys: {result.unexpected_keys[:8]}')
    if obj.get('model_architecture') is not None:
        from base_aes import ARCH
        if obj['model_architecture'] != ARCH+'_joint_lora':
            raise ValueError('LoRA checkpoint architecture mismatch')
    return obj


def load_reference_csv(args, heldout, seed, k):
    if k == 0:
        path=os.path.join(args.base_root, f'base_prompt{heldout}',f'seed_{seed}','splits','source_train.tsv')
        if not os.path.isfile(path):
            raise FileNotFoundError('Zero-shot D1/D2 requires saved source-training split, not source-dev or test: '+path)
    else:
        path=os.path.join(args.split_root,'heldout_'+heldout,f'seed_{seed}',f'fewshot_{k}.tsv')
    df=read_tsv(path,args)
    if args.trait not in df or df[args.trait].isna().any():
        raise ValueError('Invalid reference labels in '+path)
    if k>0 and (len(df)!=k or not (df[args.prompt_col]==heldout).all()):
        raise ValueError(f'Expected exactly {k} target prompt examples in {path}')
    if k==0 and (df[args.prompt_col]==heldout).any():
        raise ValueError('Zero-shot reference contamination: held-out prompt in source training!')
    return df


def process(model, args, heldout, base_seed, split_seed, adapt_seed, run_name, run_id,
            shot, base_ck, tok, test_df, test_ds, test_loader,
            meta, ranges, fallback, prompts, device, out_dir):
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    summary_path=os.path.join(out_dir,'test_only_complete.json')
    if args.skip_existing and os.path.isfile(summary_path):
        print('Skipping completed',out_dir,flush=True)
        return
    target_positions=np.asarray(test_ds[0]['candidate_values_norm'][0,:int(test_ds[0]['candidate_mask'].sum())],dtype=float)
    ref_df=load_reference_csv(args,heldout,base_seed if shot==0 else split_seed,shot)
    if shot==0:
        ref_df=source_reference_subset(ref_df,args,ranges,fallback,target_positions)
    opts=data_config(base_ck,args)
    ref_ds,ref_loader=build_loader(ref_df,tok,opts,args,meta,ranges,fallback,prompts,device)
    ref_rows=infer_representations(model,ref_loader,ref_ds,device,ranges,fallback)
    test_rows=infer_representations(model,test_loader,test_ds,device,ranges,fallback,limit=args.max_test_essays)
    if not test_rows or not ref_rows: raise RuntimeError('No test/reference representations')
    runmeta=dict(heldout_prompt=heldout, base_seed=base_seed,split_seed=split_seed,
                 adaptation_seed=adapt_seed,run_name=run_name,run_id=run_id,fewshot_k=shot,
                 reference_type=('source_training' if shot==0 else 'target_fewshot_training'))
    for feat in FEATURES:
        rows,details,met=prototype_metrics(ref_rows,test_rows,feat,target_positions,runmeta)
        rows.to_csv(os.path.join(out_dir,feat+'_per_test_essay.csv'),index=False)
        details.to_csv(os.path.join(out_dir,feat+'_per_class_similarity.csv'),index=False)
        save_json(met,os.path.join(out_dir,feat+'_summary.json'))
    rows,met=analyze_pooling(test_rows,runmeta,args.round_step)
    rows.to_csv(os.path.join(out_dir,'pooling_intervention_per_test_essay.csv'),index=False)
    met.to_csv(os.path.join(out_dir,'pooling_intervention_metrics.csv'),index=False)
    save_json({**runmeta,'n_reference':len(ref_rows),'n_test':len(test_rows),
               'target_candidate_positions':target_positions.tolist(),
               'checkpoint_type':('source_base' if shot==0 else 'adapted_best'),
               'oracle_notice':'D1 uses test gold ONLY to construct diagnostic vector; not an inference-time method',
               'test_only':True},summary_path)
    print('DONE',run_name,'K',shot,'nref',len(ref_rows),'ntest',len(test_rows),flush=True)


def main():
    args=parse_args()
    shots=tuple(sorted(set(int(x) for x in args.shots.split(',') if x.strip())))
    if not shots or not set(shots).issubset(ONLY_SHOTS):
        raise ValueError('Only 0,8,64 are supported')
    if args.zero_reference_per_level<0 or args.max_test_essays<0:
        raise ValueError('Reference/test limits must be nonnegative')
    if args.batch_size<1:raise ValueError('batch_size must be >=1')
    ids=set(int(x) for x in args.run_ids.split(',') if x.strip())
    all_data=read_tsv(args.data_path,args)
    with open(args.prompt_meta_json) as f: data=json.load(f)
    meta={normalize_prompt_id(k):v for k,v in data.get('prompts',data).items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(all_data,[args.trait])
    prompts=build_prompt_text_map()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bases=[int(x) for x in args.base_seeds.split(',')]
    splits=[int(x) for x in args.seeds.split(',')]
    print('TEST-ONLY diagnostics device=',device,'shots=',shots,flush=True)
    for heldout in [normalize_prompt_id(p) for p in args.heldout_prompts.split(',') if p.strip()]:
        split_root=os.path.join(args.split_root,'heldout_'+heldout)
        test_df=read_tsv(os.path.join(split_root,'test.tsv'),args)
        if not (test_df[args.prompt_col]==heldout).all():
            raise ValueError('Test file must contain only heldout prompt')
        runs=schedule_30(split_root,bases,splits,args.seed,args.repeat_adaptation_seed)
        tasks=[]
        if 0 in shots:
            for b in bases:
                tasks.append(dict(shot=0,base_seed=b,split_seed=b,adaptation_seed=0,run_id=0,
                                  run_name=f'zero_base_seed_{b}'))
        for run in runs:
            if ids and run['run_id'] not in ids:continue
            for k in shots:
                if k==0:continue
                tasks.append({**run,'shot':k})
        for t in tasks:
            b,s,k=t['base_seed'],t['split_seed'],t['shot']
            output_dir=os.path.join(args.output_root,'heldout_'+heldout,t['run_name'],f'k_{k}')
            if args.skip_existing and os.path.isfile(os.path.join(output_dir,'test_only_complete.json')):
                print('SKIP completed',t['run_name'],k,flush=True);continue
            bp=checkpoint_path(args,heldout,b)
            ck=load_ckpt(bp,heldout,b,args)
            opts=data_config(ck,args)
            tokenizer=AutoTokenizer.from_pretrained(bp,use_fast=True)
            test_ds,test_loader=build_loader(test_df,tokenizer,opts,args,meta,ranges,fallback,prompts,device)
            try:
                if k == 0:
                    model=create_model(ck,device)
                else:
                    ap=os.path.join(args.adapt_root,'heldout_'+heldout,t['run_name'],f'k_{k}','best_lora_trainable.pt')
                    if not os.path.isfile(ap):
                        msg='Missing adapted checkpoint '+ap
                        if args.fail_on_missing_checkpoint:raise FileNotFoundError(msg)
                        print('WARNING',msg,flush=True)
                        continue
                    model=attach_lora(create_model(ck,device),args)
                    load_adapted_weights(model,ap)
                process(model,args,heldout,b,s,t['adaptation_seed'],t['run_name'],t['run_id'],k,
                        ck,tokenizer,test_df,test_ds,test_loader,meta,ranges,fallback,prompts,
                        device,output_dir)
            finally:
                if 'model' in locals():
                    del model
                if device.type=='cuda':torch.cuda.empty_cache()
    # A generic aggregate allows comparison across runs without redefining training outputs.
    root=Path(args.output_root)
    for suffix in ['pooling_intervention_metrics.csv','D1_gold_conditioned_summary.json','D2_regression_pooled_summary.json']:
        found=sorted(root.glob('heldout_*/**/'+suffix))
        items=[]
        for f in found:
            try:
                if f.name.endswith('.json'):
                    with open(f) as fp: frame=pd.DataFrame([json.load(fp)])
                else:
                    frame=pd.read_csv(f)
            except (OSError,ValueError,pd.errors.EmptyDataError) as exc:
                print('WARNING: cannot read aggregate source',f,exc,flush=True)
                continue
            if frame.empty:
                continue
            # Repair legacy/malformed output missing identifying metadata.
            match=re.search(r'heldout_([^/]+)',f.as_posix())
            if match:
                if 'heldout_prompt' not in frame.columns:
                    frame['heldout_prompt']=match.group(1)
                else:
                    frame['heldout_prompt']=frame['heldout_prompt'].fillna(match.group(1))
            shot=re.search(r'/k_(\d+)(?:/|$)',f.as_posix())
            if shot:
                if 'fewshot_k' not in frame.columns:
                    frame['fewshot_k']=int(shot.group(1))
                else:
                    frame['fewshot_k']=frame['fewshot_k'].fillna(int(shot.group(1)))
            items.append(frame)
        if items:
            agg=pd.concat(items,ignore_index=True)
            out=root/'aggregate';out.mkdir(exist_ok=True,parents=True)
            agg.to_csv(out/(suffix.replace('.json','.csv')),index=False)
            numcols=[v for v in ('qwk','rmse','raw_rmse','nearest_accuracy_on_covered',
                                 'within_one_class','same_gold_cosine_mean','gold_vs_wrong_margin_mean') if v in agg]
            keys=[v for v in ('heldout_prompt','fewshot_k','feature','mode') if v in agg]
            if keys and numcols:
                for col in numcols:
                    agg[col]=pd.to_numeric(agg[col],errors='coerce')
                stats=agg.groupby(keys,dropna=False)[numcols].agg(['mean','std','count']).reset_index()
                stats.columns=['_'.join(str(a) for a in c if a) if isinstance(c,tuple) else c for c in stats.columns]
                stats.to_csv(out/(suffix.replace('.json','').replace('.csv','')+'_grouped.csv'),index=False)
    print('TEST-ONLY D1/D2 and pooling diagnostics complete',flush=True)

if __name__=='__main__':
    main()
