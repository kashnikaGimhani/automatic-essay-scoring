#!/usr/bin/env python3
"""E1: independent single-trait essay-only AES source training.
No rubric encoder, rubric metadata, cross-attention, or score-level supervision.
Uses the same prompt-aware essay input, score normalization, source splits and seeds
as the supplied project scripts. Requires the existing project utils.py.
"""
import os, sys, math, copy, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from tqdm.auto import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (MODEL_NAME, TRAIT_COLUMNS, set_seed, ensure_dir, save_json, normalize_prompt_id,
    build_prompt_text_map, build_score_ranges_from_hardcoded, build_global_trait_fallback,
    split_source_by_prompt, get_range_for_trait, normalize_score, denormalize_score, round_to_step, load_json)

ARCH = 'e1_single_trait_essay_only_v1'

def parse_int_list(s): return [int(x) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='E1 single-trait essay-only base training')
    p.add_argument('--data_path',required=True); p.add_argument('--output_dir',required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompt',required=True); p.add_argument('--prompt_meta_json',default=None); p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set'); p.add_argument('--text_col',default='essay'); p.add_argument('--id_col',default='essay_id')
    p.add_argument('--dev_ratio',type=float,default=.1); p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--essay_model_name',default="microsoft/deberta-v3-base"); p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
    p.add_argument('--batch_size',type=int,default=4); p.add_argument('--eval_batch_size',type=int,default=8)
    p.add_argument('--num_epochs',type=int,default=10); p.add_argument('--patience',type=int,default=3)
    p.add_argument('--num_workers',type=int,default=2); p.add_argument('--grad_accum_steps',type=int,default=1)
    p.add_argument('--warmup_ratio',type=float,default=.1); p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--max_grad_norm',type=float,default=1.); p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--head_lr',type=float,default=1e-4)
    p.add_argument('--loss_type',choices=['mse','huber'],default='mse'); p.add_argument('--huber_delta',type=float,default=1.)
    p.add_argument('--round_step',type=float,default=1.); p.add_argument('--save_split_files',action='store_true')
    p.add_argument('--run_zero_shot_eval',action='store_true'); return p.parse_args()

class EssayDataset(Dataset):
    def __init__(self,df,tokenizer,trait,prompt_col,text_col,prompt_text_map,score_ranges,global_trait_fallback,max_length=480,include_prompt_id=True,prompt_meta=None):
        self.df=df.reset_index(drop=True).copy(); self.trait=trait
        self.prompt_ids=[normalize_prompt_id(x) for x in self.df[prompt_col]]
        self.score_ranges=score_ranges; self.global_trait_fallback=global_trait_fallback
        prompts=[]
        for pid in self.prompt_ids:
            desc=(prompt_meta or {}).get(pid,{}).get('description') or prompt_text_map.get(pid,f'Prompt {pid}')
            prompts.append((f'Prompt ID: {pid}. ' if include_prompt_id else '')+f'Prompt description: {desc}')
        texts=self.df[text_col].fillna('').astype(str).tolist()
        tok=tokenizer(prompts,texts,truncation=True,padding='max_length',max_length=max_length,return_tensors='pt')
        self.input_ids=tok['input_ids']; self.attention_mask=tok['attention_mask']
        self.labels=np.zeros(len(self.df),dtype=np.float32); self.label_mask=np.zeros(len(self.df),dtype=np.float32)
        if trait not in self.df.columns: raise ValueError(f'Trait {trait} not in input columns')
        for i,(pid,raw) in enumerate(zip(self.prompt_ids,pd.to_numeric(self.df[trait],errors='coerce'))):
            if pd.isna(raw): continue
            r=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
            self.labels[i]=normalize_score(float(raw),float(r['min']),float(r['max']));self.label_mask[i]=1
    def __len__(self): return len(self.df)
    def __getitem__(self,i): return {'input_ids':self.input_ids[i],'attention_mask':self.attention_mask[i],
        'labels':torch.tensor(self.labels[i]),'label_mask':torch.tensor(self.label_mask[i]),'idx':torch.tensor(i)}

class EssayOnlyScorer(nn.Module):
    def __init__(self,essay_model_name=MODEL_NAME,dropout=.1):
        super().__init__(); self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        h=self.essay_encoder.config.hidden_size
        self.regression_head=nn.Sequential(nn.LayerNorm(h),nn.Dropout(dropout),nn.Linear(h,h//2),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(h//2,1),nn.Sigmoid())
    def forward(self,input_ids,attention_mask):
        hidden=self.essay_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        pooled=(hidden*attention_mask.unsqueeze(-1)).sum(1)/attention_mask.sum(1,keepdim=True).clamp(min=1)
        return {'preds':self.regression_head(pooled).squeeze(-1)}

def regression_loss(pred,y,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not valid.any(): return pred.sum()*0
    return F.huber_loss(pred[valid],y[valid],delta=huber_delta) if loss_type=='huber' else F.mse_loss(pred[valid],y[valid])

def evaluate_model(model,loader,ds,trait,score_ranges,global_trait_fallback,device,round_step=1.,loss_type='mse',huber_delta=1.):
    model.eval(); pred=[]; idx=[]; losses=[]
    with torch.no_grad():
        for b in loader:
            out=model(b['input_ids'].to(device),b['attention_mask'].to(device))['preds']
            loss=regression_loss(out,b['labels'].to(device),b['label_mask'].to(device),loss_type,huber_delta)
            losses.append(float(loss));pred.extend(out.cpu().tolist());idx.extend(b['idx'].tolist())
    gold=[]; estimated=[]; exact=0; within=0; predictions=[]
    for i,p in zip(idx,pred):
        pid=ds.prompt_ids[i]; valid=bool(ds.label_mask[i]); r=get_range_for_trait(score_ranges,pid,trait,global_trait_fallback)
        mn,mx=float(r['min']),float(r['max']); raw=float(denormalize_score(p,mn,mx))
        pp=float(np.clip(round_to_step(raw,round_step),mn,mx)); predictions.append((i,raw,pp))
        if valid:
            yy=float(np.clip(round_to_step(denormalize_score(ds.labels[i],mn,mx),round_step),mn,mx))
            gold.append(yy);estimated.append(pp)
    qwk=float('nan');rmse=float('nan');acc=float('nan');within_one=float('nan')
    if gold:
        rmse=float(np.sqrt(mean_squared_error(gold,estimated)));acc=float(np.mean(np.array(gold)==np.array(estimated)))
        within_one=float(np.mean(np.abs(np.array(gold)-np.array(estimated))<=round_step+1e-8))
        if len(set(gold))>1:
            try:qwk=float(cohen_kappa_score(gold,estimated,weights='quadratic'))
            except ValueError:pass
    tm={'n':len(gold),'qwk':qwk,'rmse':rmse,'accuracy':acc,'within_one_accuracy':within_one}
    return {'loss':float(np.mean(losses)) if losses else float('nan'),'mean_qwk':qwk,'mean_rmse':rmse,
        'trait_metrics':{trait:tm},'predictions':predictions}

def predict_to_dataframe(model,loader,ds,original_df,trait,score_ranges,fallback,device,round_step=1.):
    ev=evaluate_model(model,loader,ds,trait,score_ranges,fallback,device,round_step)
    result=original_df.reset_index(drop=True).copy()
    result[f'raw_pred_{trait}']=np.nan;result[f'pred_{trait}']=np.nan
    for i,raw,pp in ev['predictions']:
        result.loc[i,f'raw_pred_{trait}']=raw;result.loc[i,f'pred_{trait}']=pp
    return result

def count_parameters(model):
    return {'total':sum(p.numel() for p in model.parameters()),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)}

def public_metrics(ev):return {k:v for k,v in ev.items() if k!='predictions'}

def run_one_seed(args):
    set_seed(args.seed);ensure_dir(args.output_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=pd.read_csv(args.data_path,sep=args.sep);df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
    source=df[df[args.prompt_col]!=args.heldout_prompt].reset_index(drop=True)
    target=df[df[args.prompt_col]==args.heldout_prompt].reset_index(drop=True)
    if target.empty:raise ValueError('Heldout prompt absent from data')
    train,dev=split_source_by_prompt(source,args.prompt_col,args.dev_ratio,args.seed)
    if args.save_split_files:
        ensure_dir(os.path.join(args.output_dir,'splits'))
        train.to_csv(os.path.join(args.output_dir,'splits','source_train.tsv'),sep='\t',index=False)
        dev.to_csv(os.path.join(args.output_dir,'splits','source_dev.tsv'),sep='\t',index=False)
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[args.trait]);prompts=build_prompt_text_map()
    meta=load_json(args.prompt_meta_json) if args.prompt_meta_json else {}
    meta=meta.get('prompts',meta);meta={normalize_prompt_id(k):v for k,v in meta.items()}
    tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompts,
        score_ranges=ranges,global_trait_fallback=fallback,max_length=args.max_length,
        include_prompt_id=not args.exclude_prompt_id_in_essay_encoder,prompt_meta=meta)
    tr=EssayDataset(train,**kw);dv=EssayDataset(dev,**kw);te=EssayDataset(target,**kw)
    if not tr.label_mask.any():raise ValueError(f'No source training labels for {args.trait}')
    if not dv.label_mask.any():raise ValueError(f'No source dev labels for {args.trait}')
    gen=torch.Generator().manual_seed(args.seed)
    dl=lambda ds,bs,shuffle=False:DataLoader(ds,batch_size=bs,shuffle=shuffle,generator=gen if shuffle else None,
        num_workers=args.num_workers,pin_memory=(device.type=='cuda'))
    train_dl=dl(tr,args.batch_size,True);dev_dl=dl(dv,args.eval_batch_size);test_dl=dl(te,args.eval_batch_size)
    model=EssayOnlyScorer(args.essay_model_name,args.dropout).to(device)
    optimizer=torch.optim.AdamW([{'params':model.essay_encoder.parameters(),'lr':args.lr},
       {'params':model.regression_head.parameters(),'lr':args.head_lr}],weight_decay=args.weight_decay)
    total_steps=max(1,math.ceil(len(train_dl)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total_steps*args.warmup_ratio),total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); best=-float('inf');bad=0;history=[]
    ckdir=os.path.join(args.output_dir,'best_checkpoint');ensure_dir(ckdir)
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);tl=[]
        for step,b in enumerate(tqdm(train_dl,desc=f'{args.trait} seed={args.seed} epoch={epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                pred=model(b['input_ids'].to(device),b['attention_mask'].to(device))['preds']
                loss=regression_loss(pred,b['labels'].to(device),b['label_mask'].to(device),args.loss_type,args.huber_delta)
            scaler.scale(loss/args.grad_accum_steps).backward()
            if step%args.grad_accum_steps==0 or step==len(train_dl):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
            tl.append(float(loss.detach()))
        metrics=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
        history.append({'epoch':epoch,'train_loss':float(np.mean(tl)),'dev':metrics})
        save_json({'history':history},os.path.join(args.output_dir,'training_history.json'))
        print(f'epoch={epoch} dev_qwk={metrics["mean_qwk"]:.4f} dev_rmse={metrics["mean_rmse"]:.4f}',flush=True)
        q=metrics['mean_qwk']; improved=(not math.isnan(q) and q>best) or (not os.path.exists(os.path.join(ckdir,'best_model.pt')))
        if improved:
            best=q if not math.isnan(q) else best;bad=0
            torch.save({'model_state_dict':model.state_dict(),'model_architecture':ARCH,'trait':args.trait,
                'trait_cols':[args.trait],'essay_model_name':args.essay_model_name,'dropout':args.dropout,
                'max_length':args.max_length,'heldout_prompt':args.heldout_prompt,'seed':args.seed,
                'include_prompt_id_in_essay_encoder':not args.exclude_prompt_id_in_essay_encoder,'prompt_meta_used':bool(args.prompt_meta_json)},os.path.join(ckdir,'best_model.pt'))
            tok.save_pretrained(ckdir)
            save_json({'seed':args.seed,'heldout_prompt':args.heldout_prompt,'trait':args.trait,'model_architecture':ARCH},os.path.join(ckdir,'training_config.json'))
        else:bad+=1
        if bad>=args.patience:break
    ckpt=torch.load(os.path.join(ckdir,'best_model.pt'),map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']);model.to(device)
    final=public_metrics(evaluate_model(model,dev_dl,dv,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
    save_json(final,os.path.join(args.output_dir,'final_source_dev_metrics.json'))
    if args.run_zero_shot_eval:
        zero=public_metrics(evaluate_model(model,test_dl,te,args.trait,ranges,fallback,device,args.round_step,args.loss_type,args.huber_delta))
        save_json(zero,os.path.join(args.output_dir,f'zero_shot_heldout_{args.heldout_prompt}_metrics.json'))
        predict_to_dataframe(model,test_dl,te,target,args.trait,ranges,fallback,device,args.round_step).to_csv(
            os.path.join(args.output_dir,f'zero_shot_heldout_{args.heldout_prompt}_predictions.csv'),index=False)
    print(f'Finished base seed={args.seed} trait={args.trait}',flush=True)
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return {'seed':args.seed,'trait':args.trait,'best_dev_qwk':best,'output_dir':args.output_dir}

def main():
    args=parse_args();args.heldout_prompt=normalize_prompt_id(args.heldout_prompt);rows=[]
    for seed in parse_int_list(args.seeds):
        x=copy.copy(args);x.seed=seed;x.output_dir=os.path.join(args.output_dir,f'seed_{seed}')
        if args.skip_existing and os.path.exists(os.path.join(x.output_dir,'best_checkpoint','best_model.pt')):continue
        rows.append(run_one_seed(x))
    ensure_dir(args.output_dir);pd.DataFrame(rows).to_csv(os.path.join(args.output_dir,'base_multi_seed_summary.csv'),index=False)
if __name__=='__main__':main()
