#!/usr/bin/env python3
"""Inference-only V13 diagnostics: no optimizer, backward, adaptation or training.
Run from single_trait_scorer_v13/ beside base_aes.py and lora_adaptor.py.
Requires existing base and LoRA checkpoints, fixed test.tsv and prompt metadata.
"""
import argparse, json, math, sys, gc, warnings, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoTokenizer
from tqdm import tqdm

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(HERE.parent))
from base_aes import (SharedRubricLevelScorer, RubricLevelAESDataset,
    load_prompt_meta, get_score_level_rubric_items, ARCH)
from utils import (build_prompt_text_map, build_score_ranges_from_hardcoded,
                   build_global_trait_fallback, get_range_for_trait, normalize_prompt_id)


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_path',default='../data/asap_train_with_all_traits.tsv')
    p.add_argument('--prompt_meta_json',default='../data/asap_prompt_meta_v4.json')
    p.add_argument('--split_root',default='target_splits_v3')
    p.add_argument('--base_root',default='outputs_single_trait_v13')
    p.add_argument('--adapt_root',default='outputs_lora_single_trait_v13/lora_adaptation')
    p.add_argument('--output_dir',default='outputs_lora_single_trait_v13/diagnose_v13')
    p.add_argument('--heldout_prompt',default='2');p.add_argument('--trait',default='organization')
    p.add_argument('--base_seeds',default='12,22,32,42,52')
    p.add_argument('--split_seeds',default='12,22,32,42,52')
    p.add_argument('--adaptation_seed',type=int,default=1001)
    p.add_argument('--repeat_adaptation_seed',type=int,default=2001)
    p.add_argument('--ks',default='0,8,64')
    p.add_argument('--run_ids',default='all',help='all, or comma-separated 1..30')
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--lora_target_modules',default='query_proj,key_proj,value_proj')
    p.add_argument('--lora_r',type=int,default=8);p.add_argument('--lora_alpha',type=int,default=16)
    p.add_argument('--lora_dropout',type=float,default=0.1)
    p.add_argument('--batch_size',type=int,default=1,help='Number of essays in each forward batch')
    p.add_argument('--pair_microbatch',type=int,default=8,help='Transformer pairs per forward pass; reduce for GPU memory')
    p.add_argument('--intervention_essays',type=int,default=80,
                   help='Fixed stratified subset per run for expensive interventions; 0 means all')
    p.add_argument('--temps',default='0.25,0.5,1,2,4')
    p.add_argument('--round_step',type=float,default=1.0)
    p.add_argument('--device',default='auto');p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--save_vectors',action='store_true',help='Save candidate-specific CLS arrays in compressed npz files')
    p.add_argument('--continue_on_error',action='store_true',help='Keep processing other checkpoints after a failure; failures still cause nonzero exit')
    p.add_argument('--gpu_dtype',choices=['float16','bfloat16','float32'],default='float16',help='Model parameter dtype on GPU; float16 uses half the memory of float32')
    return p.parse_args()


def dump(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(df).to_csv(path,index=False)


def score_metrics(frame,col='pred_round'):
    f=frame.dropna(subset=['gold',col]); g=f['gold'].to_numpy(dtype=float); y=f[col].to_numpy(dtype=float)
    if not len(f):return dict(n=0,qwk=np.nan,rmse=np.nan,mae=np.nan,bias=np.nan,within_1=np.nan,accuracy=np.nan)
    qwk=float(cohen_kappa_score(g,y,weights='quadratic')) if len(np.unique(g))>1 else np.nan
    return dict(n=len(g),qwk=qwk,rmse=float(np.sqrt(np.mean((y-g)**2))),
                mae=float(np.mean(np.abs(y-g))),bias=float(np.mean(y-g)),
                within_1=float(np.mean(np.abs(y-g)<=1)),accuracy=float(np.mean(y==g)))


def cosine(a,b):
    na=np.linalg.norm(a);nb=np.linalg.norm(b)
    return float(a@b/(na*nb)) if na>1e-10 and nb>1e-10 else np.nan


def stable_softmax(z,temp=1):
    z=np.asarray(z,dtype=np.float64)/temp;v=np.exp(z-z.max());return v/v.sum()


def expected_raw(p,values,lo,hi):
    return float(lo+(hi-lo)*np.dot(p,values))


def round_score(v,lo,hi,step):
    return float(np.clip(np.floor((v-lo)/step+0.5)*step+lo,lo,hi))


def build_schedule(a):
    bs=[int(x) for x in a.base_seeds.split(',')];ss=[int(x) for x in a.split_seeds.split(',')]
    if len(bs)!=5 or len(ss)!=5 or set(bs)!=set(ss):raise ValueError('Expected matching five base/split seeds')
    ret=[];rid=0
    for b in bs:
        for s in ss:
            rid+=1;ret.append(dict(run_id=rid,base_seed=b,split_seed=s,adaptation_seed=a.adaptation_seed))
    for b in bs:
        rid+=1;ret.append(dict(run_id=rid,base_seed=b,split_seed=b,adaptation_seed=a.repeat_adaptation_seed))
    for r in ret:
        r['run_name']=f"run_{r['run_id']:02d}_B{r['base_seed']}_S{r['split_seed']}_A{r['adaptation_seed']}"
    return ret


def load_checkpoint(path):
    # Support older PyTorch installations without the weights_only argument.
    try: return torch.load(path,map_location='cpu',weights_only=False)
    except TypeError as exc:
        if 'weights_only' not in str(exc): raise
        return torch.load(path,map_location='cpu')

def load_base(a,base_seed,device):
    """Restore weights on CPU only. Transfer AFTER optional LoRA restoration."""
    folder=Path(a.base_root)/f'base_prompt{a.heldout_prompt}'/f'seed_{base_seed}'/'best_checkpoint'
    file=folder/'best_model.pt'
    if not file.exists():raise FileNotFoundError(file)
    ck=load_checkpoint(file)
    if ck.get('model_architecture')!=ARCH:raise ValueError(f"Unexpected architecture: {ck.get('model_architecture')}")
    if ck['trait_cols']!=[a.trait]:raise ValueError('Checkpoint trait does not match requested trait')
    if str(ck['heldout_prompt'])!=str(a.heldout_prompt):raise ValueError('Checkpoint target prompt mismatch')
    tokenizer=AutoTokenizer.from_pretrained(str(folder),use_fast=True)
    model=SharedRubricLevelScorer(ck['essay_model_name'],float(ck.get('dropout',.1)),[a.trait],False)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    # The full base weight dictionary consumes CPU RAM and must not be retained
    # alongside the model while processing essays.
    ck={key:value for key,value in ck.items() if key!='model_state_dict'}
    return model.eval(),tokenizer,ck


def apply_adapt(model,path,a,device):
    """Build PEFT and restore adapter/head weights on CPU, prior to GPU transfer."""
    try:from peft import LoraConfig,TaskType,get_peft_model
    except ImportError as e:raise RuntimeError('Install peft in your existing environment') from e
    checkpoint=load_checkpoint(path)
    cfg=checkpoint.get('lora_config',{})
    targets=cfg.get('target_modules',[v.strip() for v in a.lora_target_modules.split(',')])
    config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
        r=int(cfg.get('r',a.lora_r)),lora_alpha=int(cfg.get('alpha',a.lora_alpha)),
        lora_dropout=float(cfg.get('dropout',a.lora_dropout)),target_modules=targets,
        bias=cfg.get('bias','none'),use_rslora=bool(cfg.get('use_rslora',False)),
        use_dora=bool(cfg.get('use_dora',False)))
    model.essay_encoder=get_peft_model(model.essay_encoder,config)
    state=checkpoint['trainable_state_dict'];current=model.state_dict()
    unexpected=set(state)-set(current)
    if unexpected:raise ValueError(f'Unrecognized checkpoint keys: {list(unexpected)[:6]}')
    for key,v in state.items():
        if tuple(current[key].shape)!=tuple(v.shape):raise ValueError(f'Shape mismatch: {key}')
    # Warn on missing trainable keys, do not silently allow incomplete adapters.
    required=[n for n,p in model.named_parameters() if 'lora_' in n]
    missing=[n for n in required if n not in state]
    if missing:raise RuntimeError(f'Adapter checkpoint missing LoRA tensors: {missing[:6]}')
    model.load_state_dict(state,strict=False)
    del current,checkpoint,state
    return model.eval()


def gpu_report(label,device):
    if device.type!='cuda':return
    free,total=torch.cuda.mem_get_info(device)
    alloc=torch.cuda.memory_allocated(device)
    reserved=torch.cuda.memory_reserved(device)
    print(f'GPU {label}: free={free/2**30:.2f} GiB / total={total/2**30:.2f} GiB; '
          f'PyTorch allocated={alloc/2**30:.2f} GiB reserved={reserved/2**30:.2f} GiB',flush=True)


def move_to_gpu(model,a,device):
    """Only one transfer, after restoring base + LoRA. Downcast on CPU first."""
    if device.type=='cuda':
        gpu_report('before model transfer',device)
        dtype={'float16':torch.float16,'bfloat16':torch.bfloat16,'float32':torch.float32}[a.gpu_dtype]
        if dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requested bfloat16 but assigned CUDA GPU does not support it')
        # For 32-bit original checkpoints, halving BEFORE moving to GPU prevents
        # peak temporary GPU allocations while converting parameters.
        model=model.to(dtype=dtype)
        estimated=sum(p.numel()*p.element_size() for p in model.parameters())
        free,_=torch.cuda.mem_get_info(device)
        print(f'Model parameters + buffers estimated: {estimated/2**20:.1f} MiB; '
              f'GPU free before transfer: {free/2**20:.1f} MiB',flush=True)
        if free < estimated+256*2**20:
            raise RuntimeError('Not enough free GPU VRAM to load the model safely. '
                               'Check CUDA_VISIBLE_DEVICES and nvidia-smi output.')
    model=model.to(device).eval()
    gpu_report('after model transfer',device)
    return model


def build_dataset(a,frame,tok,ck,meta,ranges,fallback):
    ds=RubricLevelAESDataset(frame,essay_tokenizer=tok,trait_cols=[a.trait],
        prompt_col=a.prompt_col,text_col=a.text_col,prompt_text_map=build_prompt_text_map(),
        score_ranges=ranges,global_trait_fallback=fallback,
        max_length=int(ck['max_length']),prompt_meta=meta,
        score_rubric_text_field=ck.get('score_rubric_text_field','cross_attention_score_texts'),
        essay_token_budget=int(ck['essay_token_budget']),
        rubric_token_budget=int(ck['rubric_token_budget']),
        include_score_number=bool(ck.get('include_score_number',False)))
    ds.include_score_number=bool(ck.get('include_score_number',False))
    return ds

@torch.inference_mode()
def encode_pairs(model,ids,masks,device,microbatch):
    hs=[];zs=[]
    for start in range(0,len(ids),microbatch):
        sl=slice(start,start+microbatch)
        out=model.essay_encoder(input_ids=ids[sl].to(device),attention_mask=masks[sl].to(device))
        h=out.last_hidden_state[:,0,:]
        z=model.matching_head(h).squeeze(-1)
        hs.append(h.detach().float().cpu().numpy());zs.append(z.detach().float().cpu().numpy())
    return np.concatenate(hs,axis=0),np.concatenate(zs,axis=0)


def base_evaluation(a,model,ds,frame,ranges,fallback,device,run,k):
    rows=[];rep=[];pairs=[];vectors=[];probs_by_essay=[]
    for start in tqdm(range(0,len(ds),a.batch_size),desc=f"B{run['base_seed']} run{run['run_id']} k{k} baseline",leave=False):
        for idx in range(start,min(start+a.batch_size,len(ds))):
            sample=ds[idx];valid=int(sample['candidate_mask'][0].sum())
            h,z=encode_pairs(model,sample['input_ids'][:valid],sample['attention_mask'][:valid],device,a.pair_microbatch)
            p=stable_softmax(z);values=sample['candidate_values_norm'][0,:valid].numpy()
            scores=np.array([v for v,_ in ds.rubric_items[ds.prompt_ids[idx]][a.trait]],float)
            gold=float(frame.iloc[idx][a.trait]);goldidx=int(sample['score_class_labels'][0]);pid=ds.prompt_ids[idx]
            bounds=get_range_for_trait(ranges,pid,a.trait,fallback);lo=float(bounds['min']);hi=float(bounds['max'])
            expected=expected_raw(p,values,lo,hi);argmax=lo+(hi-lo)*values[int(p.argmax())]
            goldp=float(p[goldidx]);entropy=float(-(p*np.log(np.maximum(p,1e-15))).sum())
            wrong=float(max(z[j] for j in range(valid) if j!=goldidx)) if valid>1 else np.nan
            item=dict(**run,k=k,essay_idx=idx,essay_id=str(frame.iloc[idx].get(a.id_col,idx)),gold=gold,
                gold_class=goldidx,score_min=lo,score_max=hi,raw_expected=expected,
                pred_round=round_score(expected,lo,hi,a.round_step),
                raw_argmax=argmax,argmax_round=round_score(argmax,lo,hi,a.round_step),
                argmax_class=int(p.argmax()),argmax_correct=int(p.argmax()==goldidx),
                argmax_distance=abs(int(p.argmax())-goldidx),gold_rank=int(1+sum(z>z[goldidx])),
                gold_margin=float(z[goldidx]-wrong),gold_probability=goldp,max_probability=float(p.max()),
                entropy=entropy,normalized_entropy=entropy/np.log(valid) if valid>1 else 0,
                log_loss=-math.log(max(goldp,1e-15)),
                brier=float(np.sum((p-np.eye(valid)[goldidx])**2)),
                logits=json.dumps(z.tolist()),probabilities=json.dumps(p.tolist()),
                candidate_scores=json.dumps(scores.tolist()))
            rows.append(item);vectors.append(h)
            for c in range(valid):
                probs_by_essay.append(dict(**run,k=k,essay_idx=idx,gold=gold,candidate_index=c,
                    candidate_score=float(scores[c]),logit=float(z[c]),probability=float(p[c]),
                    is_gold=int(c==goldidx),head_pred_index=int(p.argmax())))
            for j in range(valid):
                for l in range(j+1,valid):
                    pairs.append(dict(**run,k=k,essay_idx=idx,gold=gold,level_a=float(scores[j]),
                        level_b=float(scores[l]),level_distance=abs(float(scores[l]-scores[j])),
                        cosine=cosine(h[j],h[l]),euclidean=float(np.linalg.norm(h[j]-h[l])),
                        logit_gap_abs=float(abs(z[j]-z[l])),
                        projection_gap=float(z[j]-z[l])))
    return pd.DataFrame(rows),pd.DataFrame(probs_by_essay),pd.DataFrame(pairs),vectors


def representation_quality(rows,vectors,run,k):
    # Fixed candidate criterion, compared across essays of different true qualities.
    out=[];center=[];scores=sorted(set(rows.gold.dropna().astype(float)))
    levels=len(vectors[0])
    for c in range(levels):
        for s in scores:
            ids=np.where(rows.gold.to_numpy(dtype=float)==s)[0]
            if not len(ids):continue
            arr=np.stack([vectors[i][c] for i in ids]);cent=arr.mean(axis=0)
            center.append((c,s,cent))
            deviations=np.array([cosine(v,cent) for v in arr])
            out.append(dict(**run,k=k,candidate_index=c,gold_score=s,n=len(ids),
                            type='within_score',comparison_score=s,
                            cosine=float(np.nanmean(deviations)),euclidean=float(np.mean(np.linalg.norm(arr-cent,axis=1)))))
    for i,(c,s,v) in enumerate(center):
        for d,t,w in center[i+1:]:
            if c!=d:continue
            out.append(dict(**run,k=k,candidate_index=c,gold_score=s,n=np.nan,
                            type='between_score_centroid',comparison_score=t,
                            cosine=cosine(v,w),euclidean=float(np.linalg.norm(v-w))))
    # Nearest score-centroid resubstitution is descriptive, not a heldout probe.
    nearest=[]
    for c in range(levels):
        cent={s:v for cc,s,v in center if cc==c}
        for i,vectors_i in enumerate(vectors):
            guess=min(cent,key=lambda s:np.linalg.norm(vectors_i[c]-cent[s]))
            nearest.append(dict(**run,k=k,candidate_index=c,essay_idx=i,
                                gold=float(rows.iloc[i].gold),nearest_centroid_score=float(guess),
                                correct=float(guess==rows.iloc[i].gold)))
    return pd.DataFrame(out),pd.DataFrame(nearest)


def intervention_ids(a,ds,idx,tok,meta,variant):
    pid=ds.prompt_ids[idx];items=ds.rubric_items[pid][a.trait]
    C=len(items);original=ds[idx]
    if variant=='original':return original['input_ids'][:C],original['attention_mask'][:C]
    descs=[str(text) for _,text in items]
    if variant=='reversed':descs=descs[::-1]
    elif variant=='identical':descs=[descs[C//2]]*C
    elif variant=='random_words':descs=['unrelated stone river bicycle weather music '*25]*C
    elif variant=='blank':descs=['']*C
    elif variant=='wrong_trait':
        source=meta.get(pid,{})
        data=source.get('cross_attention_score_texts',{})
        other=next((t for t in sorted(data) if t!=a.trait and isinstance(data[t],dict) and data[t]),None)
        if other is None:return None,None
        alt=get_score_level_rubric_items(meta,pid,other)
        descs=[alt[round(j*(len(alt)-1)/max(C-1,1))][1] for j in range(C)]
    elif variant=='description_only':pass
    else:raise ValueError(variant)
    # Reuse exact original essay token segment from the source dataset formatting.
    description=meta.get(pid,{}).get('description') or build_prompt_text_map().get(pid,'')
    pctx=f'Prompt ID: {pid}. Prompt description: {description}. '
    essay=f'{pctx} Essay: {str(ds.df.iloc[idx].get(a.text_col,""))}'
    # Honor baseline include-prompt-ID flag using actual original token sequence if available.
    essay_ids=tok.encode(essay,add_special_tokens=False,truncation=True,max_length=ds.essay_token_budget)
    # Recover essay tokens from original pair rather than reconstructing context flags.
    original_ids=original['input_ids'][0].tolist()
    # First segment ends at first separator; DeBERTa uses a SEP token.
    sep=tok.sep_token_id
    try:firstsep=original_ids.index(sep);essay_ids=original_ids[1:firstsep]
    except ValueError:pass
    ids=[];att=[]
    for j,(score,_) in enumerate(items):
        prefix='' if variant=='description_only' else f'Trait: {a.trait.replace("_"," ")}. '
        # Actual model settings govern whether score numbers were present; read original raw prefix when possible.
        if ds.rubric_items and getattr(ds,'include_score_number',False):prefix+=f'Score level: {score:g}. '
        rubric=prefix+'Criteria: '+descs[j]
        rubric_ids=tok.encode(rubric,add_special_tokens=False,truncation=True,max_length=ds.rubric_token_budget)
        en=tok.prepare_for_model(essay_ids,rubric_ids,add_special_tokens=True,
            truncation=False,padding='max_length',max_length=ds.max_length,return_attention_mask=True)
        ids.append(en['input_ids']);att.append(en['attention_mask'])
    return torch.tensor(ids,dtype=torch.long),torch.tensor(att,dtype=torch.long)


def interventions(a,model,ds,frame,original_rows,original_vecs,tok,meta,ranges,fallback,device,run,k):
    # Fixed stratified subset: includes all gold score groups if capacity allows.
    by_score=defaultdict(list)
    for idx,row in original_rows.iterrows():by_score[float(row.gold)].append(idx)
    if a.intervention_essays<=0 or a.intervention_essays>=len(ds):chosen=list(range(len(ds)))
    else:
        rng=np.random.default_rng(20261104)
        for group in by_score.values():rng.shuffle(group)
        chosen=[]
        while len(chosen)<a.intervention_essays and any(by_score.values()):
            for s in sorted(by_score):
                if by_score[s] and len(chosen)<a.intervention_essays:chosen.append(by_score[s].pop())
    chosen=sorted(chosen);out=[];rep=[]
    variants=['original','description_only','reversed','identical','random_words','blank','wrong_trait']
    for idx in tqdm(chosen,desc=f'run{run["run_id"]} k{k} rubric interventions',leave=False):
        baseline=original_rows.iloc[idx];h0=original_vecs[idx]
        pid=ds.prompt_ids[idx];scores=np.array([s for s,_ in ds.rubric_items[pid][a.trait]])
        lo=float(baseline.score_min);hi=float(baseline.score_max)
        values=(scores-scores.min())/(scores.max()-scores.min()) if scores.max()>scores.min() else scores*0
        for variant in variants:
            if variant=='original':
                h=h0;z=np.array(json.loads(baseline.logits))
            else:
                ids,masks=intervention_ids(a,ds,idx,tok,meta,variant)
                if ids is None:continue
                h,z=encode_pairs(model,ids,masks,device,a.pair_microbatch)
            p=stable_softmax(z)
            raw=expected_raw(p,values,lo,hi)
            out.append(dict(**run,k=k,essay_idx=idx,gold=float(baseline.gold),condition=variant,
                raw_expected=raw,pred_round=round_score(raw,lo,hi,a.round_step),
                raw_argmax=lo+(hi-lo)*values[p.argmax()],
                argmax_round=round_score(lo+(hi-lo)*values[p.argmax()],lo,hi,a.round_step),
                argmax_class=int(p.argmax()),gold_probability=float(p[int(baseline.gold_class)]),
                normalized_entropy=float(-(p*np.log(np.maximum(p,1e-15))).sum()/np.log(len(p))),
                score_change=float(raw-baseline.raw_expected),
                logit_l2_change=float(np.linalg.norm(z-np.array(json.loads(baseline.logits)))),
                probability_l1_change=float(np.abs(p-np.array(json.loads(baseline.probabilities))).sum()),
                mean_rep_cosine_to_original=float(np.mean([cosine(h[j],h0[j]) for j in range(len(h))])),
                logits=json.dumps(z.tolist()),probabilities=json.dumps(p.tolist())))
            for c in range(len(h)):
                rep.append(dict(**run,k=k,essay_idx=idx,condition=variant,
                    candidate_score=float(scores[c]),cosine_original=cosine(h[c],h0[c]),
                    euclidean_original=float(np.linalg.norm(h[c]-h0[c])),
                    logit_difference=float(z[c]-json.loads(baseline.logits)[c])))
    return pd.DataFrame(out),pd.DataFrame(rep)


def main():
    a=args_parser();dest=Path(a.output_dir);dest.mkdir(parents=True,exist_ok=True)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda':
        torch.cuda.set_device(0)
        gpu_report('startup',device)
    meta=load_prompt_meta(a.prompt_meta_json)
    full=pd.read_csv(a.data_path,sep=a.sep);full[a.prompt_col]=full[a.prompt_col].map(normalize_prompt_id)
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(full,[a.trait])
    test_path=Path(a.split_root)/f'heldout_{a.heldout_prompt}'/'test.tsv'
    if not test_path.is_file():
        raise FileNotFoundError(f'Fixed test file missing: {test_path.resolve()} (working directory: {Path.cwd()})')
    print(f'DIAGNOSTIC: working directory = {Path.cwd()}',flush=True)
    print(f'DIAGNOSTIC: test file = {test_path.resolve()}',flush=True)
    print(f'DIAGNOSTIC: base root = {Path(a.base_root).resolve()}',flush=True)
    print(f'DIAGNOSTIC: adapted root = {Path(a.adapt_root).resolve()}',flush=True)
    test=pd.read_csv(test_path,sep='\t');test[a.prompt_col]=test[a.prompt_col].map(normalize_prompt_id)
    test[a.trait]=pd.to_numeric(test[a.trait],errors='coerce')
    test=test[test[a.trait].notna()].reset_index(drop=True)
    if not (test[a.prompt_col].astype(str)==str(a.heldout_prompt)).all():raise ValueError('Test data includes other prompts')
    schedule=build_schedule(a)
    dump(schedule,dest/'run_schedule.csv')
    wanted={int(v) for v in a.run_ids.split(',')} if a.run_ids!='all' else set(range(1,31))
    ks=[int(x) for x in a.ks.split(',')]
    temps=[float(x) for x in a.temps.split(',')]
    if any(t<=0 for t in temps):raise ValueError('Temperatures must be positive')
    status=[];all_metrics=[];n_skipped=0;n_failed=0;n_success=0
    # Show checkpoint paths before any expensive transformer forward pass.
    for b in [int(v) for v in a.base_seeds.split(',')]:
        check=Path(a.base_root)/f'base_prompt{a.heldout_prompt}'/f'seed_{b}'/'best_checkpoint'/'best_model.pt'
        print(f'BASE CHECK B={b}: {check}  EXISTS={check.is_file()}',flush=True)
    if any(k>0 for k in ks):
        for k in [x for x in ks if x>0]:
            r=next((r for r in schedule if r['run_id'] in wanted),None)
            if r:
                check=Path(a.adapt_root)/f'heldout_{a.heldout_prompt}'/r['run_name']/f'k_{k}'/'best_rubric_level_trainable.pt'
                print(f'ADAPT CHECK run={r["run_id"]} k={k}: {check}  EXISTS={check.is_file()}',flush=True)
    for run in schedule:
        if run['run_id'] not in wanted:continue
        for k in ks:
            # Zero-shot checkpoints are identical for runs sharing a base seed.
            if k==0 and any(q['base_seed']==run['base_seed'] and q['k']==0 for q in status if q.get('status')=='ok'):continue
            unit=dest/f"k_{k}"/run['run_name']
            if a.skip_existing and (unit/'complete.json').exists():
                n_skipped+=1
                print(f'SKIP existing COMPLETE: {unit}',flush=True)
                continue
            unit.mkdir(parents=True,exist_ok=True)
            model=None
            try:
                model,tok,ck=load_base(a,run['base_seed'],device)
                if k:
                    patch=Path(a.adapt_root)/f'heldout_{a.heldout_prompt}'/run['run_name']/f'k_{k}'/'best_rubric_level_trainable.pt'
                    if not patch.exists():raise FileNotFoundError(patch)
                    model=apply_adapt(model,patch,a,device)
                model=move_to_gpu(model,a,device)
                ds=build_dataset(a,test,tok,ck,meta,ranges,fallback)
                baseline,levels,pairs,vectors=base_evaluation(a,model,ds,test,ranges,fallback,device,run,k)
                dump(baseline,unit/'essay_diagnostics.csv')
                per_score=baseline.groupby('gold',dropna=False).agg(
                    n_essays=('essay_idx','size'),mean_raw_expected=('raw_expected','mean'),
                    mean_raw_argmax=('raw_argmax','mean'),exact_expected=('pred_round',lambda x: np.nan),
                    gold_top1_rate=('argmax_correct','mean'),mean_gold_rank=('gold_rank','mean'),
                    mean_gold_margin=('gold_margin','mean'),mean_entropy=('normalized_entropy','mean'),
                    mean_gold_probability=('gold_probability','mean')).reset_index()
                per_score['expected_bias']=per_score.mean_raw_expected-per_score.gold
                per_score['argmax_bias']=per_score.mean_raw_argmax-per_score.gold
                per_score['exact_expected']=[float(np.mean(g.pred_round==g.gold)) for _,g in baseline.groupby('gold',sort=True)]
                per_score['exact_argmax']=[float(np.mean(g.argmax_round==g.gold)) for _,g in baseline.groupby('gold',sort=True)]
                dump(per_score,unit/'score_group_prediction_and_matching.csv')
                dump(levels,unit/'candidate_level_logits_probabilities.csv')
                dump(pairs,unit/'within_essay_representation_pairs.csv')
                grp,nearest=representation_quality(baseline,vectors,run,k)
                dump(grp,unit/'score_group_representations.csv')
                dump(nearest,unit/'nearest_centroid_descriptive.csv')
                if a.save_vectors:
                    np.savez_compressed(unit/'joint_cls_vectors.npz',vectors=np.stack(vectors).astype(np.float16),
                                        gold=baseline.gold.to_numpy(),essay_id=baseline.essay_id.to_numpy())
                rows=[];temp_rows=[]
                for name,col in [('expected','pred_round'),('argmax','argmax_round')]:
                    rows.append(dict(**run,k=k,condition=name,**score_metrics(baseline,col)))
                for temp in temps:
                    tempitems=[]
                    for _,r in baseline.iterrows():
                        z=json.loads(r.logits);scores=np.array(json.loads(r.candidate_scores))
                        values=(scores-scores.min())/(scores.max()-scores.min()) if scores.max()>scores.min() else scores*0
                        p=stable_softmax(z,temp)
                        raw=expected_raw(p,values,r.score_min,r.score_max)
                        tempitems.append(dict(**run,k=k,essay_idx=int(r.essay_idx),gold=float(r.gold),temperature=temp,
                            raw_expected=raw,pred_round=round_score(raw,r.score_min,r.score_max,a.round_step),
                            max_probability=float(p.max()),entropy=float(-(p*np.log(np.maximum(p,1e-15))).sum())))
                    df=pd.DataFrame(tempitems);temp_rows.extend(tempitems)
                    rows.append(dict(**run,k=k,condition=f'temperature_{temp:g}',**score_metrics(df)))
                dump(temp_rows,unit/'temperature_per_essay.csv')
                iv,ir=interventions(a,model,ds,test,baseline,vectors,tok,meta,ranges,fallback,device,run,k)
                dump(iv,unit/'rubric_intervention_per_essay.csv')
                dump(ir,unit/'rubric_intervention_level_changes.csv')
                for condition,part in iv.groupby('condition'):
                    rows.append(dict(**run,k=k,condition=f'rubric_{condition}',**score_metrics(part)))
                met=pd.DataFrame(rows);dump(met,unit/'condition_metrics.csv');all_metrics.extend(rows)
                # Head confidence reliability; descriptive test-set metric, no recalibration fitted.
                cal=baseline.copy();cal['confidence_bin']=np.minimum(9,np.floor(cal.max_probability*10).astype(int))
                reliability=cal.groupby('confidence_bin').agg(n=('gold','size'),
                    confidence=('max_probability','mean'),head_accuracy=('argmax_correct','mean')).reset_index()
                reliability['absolute_gap']=np.abs(reliability.confidence-reliability.head_accuracy)
                dump(reliability,unit/'matching_head_reliability.csv')
                # Summary contains no train/dev split usage or model changes.
                record=dict(**run,k=k,status='ok',n_essays=len(baseline),n_intervention_essays=int(iv.essay_idx.nunique()),
                            mean_gold_margin=float(baseline.gold_margin.mean()),
                            gold_top1_rate=float(baseline.argmax_correct.mean()),
                            mean_normalized_entropy=float(baseline.normalized_entropy.mean()),
                            mean_gold_probability=float(baseline.gold_probability.mean()),
                            head_ece=float((reliability.n*reliability.absolute_gap).sum()/reliability.n.sum()))
                status.append(record);n_success+=1
                (unit/'complete.json').write_text(json.dumps(record,indent=2))
                print('COMPLETE',run['run_name'],'k=',k, 'expected QWK=',round(rows[0]['qwk'],4),flush=True)
            except Exception as e:
                n_failed+=1
                err=dict(**run,k=k,status='error',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
                status.append(err)
                print('\nFAILED DIAGNOSTIC RUN:',err['run_name'],'k=',k,flush=True)
                traceback.print_exc()
                dump(status,dest/'run_status.csv')
                if not a.continue_on_error:
                    raise RuntimeError(f'Diagnostic aborted on first failed run; see {dest / "run_status.csv"}') from e
            finally:
                del model
                gc.collect()
                if device.type=='cuda':
                    torch.cuda.empty_cache()
                    gpu_report('after cleanup',device)
            dump(status,dest/'run_status.csv');dump(all_metrics,dest/'condition_metrics_all_runs.csv')
    if all_metrics:
        df=pd.DataFrame(all_metrics)
        agg=df.groupby(['k','condition'],dropna=False).agg(n_runs=('qwk','count'),
            mean_qwk=('qwk','mean'),sd_qwk=('qwk','std'),mean_rmse=('rmse','mean'),
            mean_mae=('mae','mean'),mean_bias=('bias','mean'),mean_accuracy=('accuracy','mean'),
            mean_within_1=('within_1','mean')).reset_index()
        dump(agg,dest/'condition_metrics_aggregate.csv')
    # Lightweight cross-run aggregations to simplify diagnosis without uploading hundreds of files.
    successful=[r for r in status if r.get('status')=='ok']
    collections={
        'score_group_prediction_and_matching.csv':['k','gold'],
        'within_essay_representation_pairs.csv':['k','level_distance'],
        'score_group_representations.csv':['k','type','candidate_index','gold_score','comparison_score'],
        'rubric_intervention_per_essay.csv':['k','condition'],
        'matching_head_reliability.csv':['k','confidence_bin'],
    }
    for filename,groupcols in collections.items():
        frames=[]
        for r in successful:
            f=dest/f"k_{r['k']}"/r['run_name']/filename
            if f.exists():
                data=pd.read_csv(f)
                data['diagnostic_run_id']=r['run_id']
                frames.append(data)
        if not frames:continue
        union=pd.concat(frames,ignore_index=True)
        numeric=[c for c in union.select_dtypes(include='number').columns
                 if c not in set(groupcols+['run_id','diagnostic_run_id','base_seed','split_seed',
                                            'adaptation_seed','essay_idx','candidate_index','n_essays','n'])]
        if filename=='score_group_representations.csv':
            numeric=[c for c in numeric if c not in ['comparison_score','gold_score']]
        groupcols=[c for c in groupcols if c in union.columns]
        if numeric:
            aggregated=union.groupby(groupcols,dropna=False)[numeric].mean().reset_index()
            count=union.groupby(groupcols,dropna=False).size().reset_index(name='n_records')
            aggregated=aggregated.merge(count,on=groupcols)
            dump(aggregated,dest/('aggregate_'+filename))
    print(f'RUN SUMMARY: successful={n_success}, skipped_existing={n_skipped}, failed={n_failed}',flush=True)
    if n_success==0 and n_skipped==0:
        raise RuntimeError('No diagnostic run completed. Inspect the FAILED tracebacks and checkpoint paths above.')
    if n_failed:
        raise RuntimeError(f'{n_failed} diagnostics failed. See {dest / "run_status.csv"} and stderr.')
    print('FINISHED SUCCESSFULLY. See',dest,'for results, status, and component diagnostics.',flush=True)

if __name__=='__main__':main()
