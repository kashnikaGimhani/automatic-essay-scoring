#!/usr/bin/env python3
"""E2: independent single-trait rubric-level matching AES.
Score is the expectation over ordered rubric-level compatibility logits.
Uses E1 prompt-aware essay inputs, source splits, seeds, and MSE objective.
Requires existing project utils.py and prompt score-level metadata.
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

ARCH = 'e2_single_trait_rubric_level_matching_v1'

def parse_int_list(s): return [int(x) for x in str(s).split(',') if x.strip()]

def parse_args():
    p=argparse.ArgumentParser(description='E2 single-trait rubric matching base training')
    p.add_argument('--data_path',required=True); p.add_argument('--output_dir',required=True)
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS))
    p.add_argument('--heldout_prompt',required=True); p.add_argument('--prompt_meta_json',required=True); p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set'); p.add_argument('--text_col',default='essay'); p.add_argument('--id_col',default='essay_id')
    p.add_argument('--dev_ratio',type=float,default=.1); p.add_argument('--seeds',default='12,22,32,42,52')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--essay_model_name',default=MODEL_NAME); p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--rubric_model_name',default='roberta-base'); p.add_argument('--rubric_max_length',type=int,default=256)
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--cross_attn_heads',type=int,default=8);p.add_argument('--freeze_rubric_encoder',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--rubric_lr',type=float,default=1e-5);p.add_argument('--match_lr',type=float,default=1e-4)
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

def rubric_levels(prompt_meta, prompt_id, trait, field):
    """Read only genuine trait score-level descriptions; no fabricated rubrics."""
    meta=prompt_meta.get(prompt_id,{})
    bank=meta.get(field,{})
    candidate=bank.get(trait,{}) if isinstance(bank,dict) else {}
    if not candidate:
        candidate=(meta.get('cross_attention_score_texts') or {}).get(trait,{})
    if not candidate:
        candidate=(meta.get('trait_score_level_directions') or {}).get(trait,{})
    if not isinstance(candidate,dict):return []
    result=[]
    for k,v in candidate.items():
        try: level=float(k)
        except (ValueError,TypeError):continue
        text=str(v).strip()
        if text:result.append((level,text))
    return sorted(result,key=lambda x:x[0])

class RubricLevelDataset(EssayDataset):
    def __init__(self,*args,rubric_tokenizer=None,rubric_max_length=256,
                 score_rubric_text_field='cross_attention_score_texts',**kwargs):
        super().__init__(*args,**kwargs)
        if rubric_tokenizer is None:raise ValueError('rubric_tokenizer is required')
        trait=self.trait; meta=kwargs.get('prompt_meta') or {}
        self.rubric_bank={}; self.max_candidates=1
        for pid in sorted(set(self.prompt_ids)):
            items=rubric_levels(meta,pid,trait,score_rubric_text_field)
            self.rubric_bank[pid]=items;self.max_candidates=max(self.max_candidates,len(items))
        self.rubric_cache={}
        for pid,items in self.rubric_bank.items():
            count=len(items)
            if count < 2 and any(self.label_mask[i] for i,p in enumerate(self.prompt_ids) if p==pid):
                raise ValueError(f'Missing/insufficient score-level rubrics for trait={trait} prompt={pid}: {count} levels; inspect metadata')
            text=[x[1] for x in items]+['']*(self.max_candidates-count)
            encoded=rubric_tokenizer(text,truncation=True,padding='max_length',max_length=rubric_max_length,return_tensors='pt')
            mask=torch.zeros(self.max_candidates,dtype=torch.float32)
            values=torch.zeros(self.max_candidates,dtype=torch.float32)
            if count:
                mask[:count]=1
                vals=[x[0] for x in items]
                low,high=min(vals),max(vals)
                for j,v in enumerate(vals):values[j]=(v-low)/(high-low) if high>low else 0
            self.rubric_cache[pid]={'rubric_ids':encoded['input_ids'],
                'rubric_mask':encoded['attention_mask'],'candidate_mask':mask,'candidate_values':values}
    def __getitem__(self,i):
        b=super().__getitem__(i)
        b.update(self.rubric_cache[self.prompt_ids[i]])
        return b

class RubricLevelScorer(nn.Module):
    """No direct essay-only scoring branch: one learned score per rubric level."""
    def __init__(self,essay_model_name=MODEL_NAME,dropout=.1,rubric_model_name='roberta-base',
                 cross_attn_heads=8,freeze_rubric_encoder=True):
        super().__init__()
        self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        self.rubric_encoder=AutoModel.from_pretrained(rubric_model_name)
        h=self.essay_encoder.config.hidden_size
        rh=self.rubric_encoder.config.hidden_size
        if h%cross_attn_heads:raise ValueError('Essay hidden size not divisible by number of heads')
        self.rubric_projection=nn.Linear(rh,h) if h!=rh else nn.Identity()
        self.cross_attention=nn.MultiheadAttention(h,cross_attn_heads,batch_first=True,dropout=dropout)
        self.evidence_norm=nn.LayerNorm(h)
        self.matching_head=nn.Sequential(nn.LayerNorm(4*h),nn.Dropout(dropout),
            nn.Linear(4*h,h//2),nn.GELU(),nn.Dropout(dropout),nn.Linear(h//2,1))
        self.freeze_rubric_encoder=freeze_rubric_encoder
        if freeze_rubric_encoder:
            for param in self.rubric_encoder.parameters():param.requires_grad=False
    def train(self,mode=True):
        super().train(mode)
        if self.freeze_rubric_encoder:self.rubric_encoder.eval()
        return self
    def forward(self,input_ids,attention_mask,rubric_ids,rubric_mask,candidate_mask,candidate_values):
        essays=self.essay_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        b,c,r=rubric_ids.shape
        flat_ids=rubric_ids.reshape(b*c,r); flat_mask=rubric_mask.reshape(b*c,r)
        # Encode unique level descriptions within each batch (typically one prompt).
        concat=torch.cat([flat_ids,flat_mask],dim=-1)
        unique,inverse=torch.unique(concat,dim=0,return_inverse=True)
        ids=unique[:,:r];mask=unique[:,r:]
        if self.freeze_rubric_encoder:
            with torch.no_grad():rh=self.rubric_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        else:rh=self.rubric_encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        rv=self.rubric_projection((rh*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1))
        rubric=rv[inverse].reshape(b,c,-1)
        evidence,_=self.cross_attention(rubric,essays,essays,key_padding_mask=~attention_mask.bool(),need_weights=False)
        evidence=self.evidence_norm(evidence)
        pair=torch.cat([rubric,evidence,rubric*evidence,torch.abs(rubric-evidence)],dim=-1)
        logits=self.matching_head(pair).squeeze(-1)
        logits=logits.float().masked_fill(candidate_mask<.5,-1e9)
        weights=torch.softmax(logits,dim=-1)*candidate_mask.float()
        weights=weights/weights.sum(-1,keepdim=True).clamp(min=1e-8)
        preds=(weights*candidate_values.float()).sum(-1)
        return {'preds':preds,'level_logits':logits,'level_weights':weights}

def forward_batch(model,b,device):
    return model(b['input_ids'].to(device),b['attention_mask'].to(device),
       b['rubric_ids'].to(device),b['rubric_mask'].to(device),
       b['candidate_mask'].to(device),b['candidate_values'].to(device))

def regression_loss(pred,y,mask,loss_type='mse',huber_delta=1.):
    valid=mask>.5
    if not valid.any(): return pred.sum()*0
    return F.huber_loss(pred[valid],y[valid],delta=huber_delta) if loss_type=='huber' else F.mse_loss(pred[valid],y[valid])

def evaluate_model(model,loader,ds,trait,score_ranges,global_trait_fallback,device,round_step=1.,loss_type='mse',huber_delta=1.):
    model.eval(); pred=[]; idx=[]; losses=[]
    with torch.no_grad():
        for b in loader:
            out=forward_batch(model,b,device)['preds']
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
    # Store score-level matching probabilities for rubric-dependence investigations.
    model.eval()
    level_outputs={}
    with torch.no_grad():
        for b in loader:
            out=forward_batch(model,b,device)
            weights=out['level_weights'].cpu().numpy()
            for idx,w in zip(b['idx'].tolist(),weights):
                valid=int(ds.rubric_cache[ds.prompt_ids[idx]]['candidate_mask'].sum().item())
                level_outputs[idx]=json.dumps([float(x) for x in w[:valid]])
    result[f'level_weights_{trait}']=[level_outputs.get(i,'') for i in range(len(result))]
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
    rtok=AutoTokenizer.from_pretrained(args.rubric_model_name,use_fast=True)
    kw=dict(tokenizer=tok,trait=args.trait,prompt_col=args.prompt_col,text_col=args.text_col,prompt_text_map=prompts,
        score_ranges=ranges,global_trait_fallback=fallback,max_length=args.max_length,
        include_prompt_id=not args.exclude_prompt_id_in_essay_encoder,prompt_meta=meta,
        rubric_tokenizer=rtok,rubric_max_length=args.rubric_max_length,score_rubric_text_field=args.score_rubric_text_field)
    tr=RubricLevelDataset(train,**kw);dv=RubricLevelDataset(dev,**kw);te=RubricLevelDataset(target,**kw)
    if not tr.label_mask.any():raise ValueError(f'No source training labels for {args.trait}')
    if not dv.label_mask.any():raise ValueError(f'No source dev labels for {args.trait}')
    for part,dset in [('source_train',tr),('source_dev',dv),('target_test',te)]:
        n=int(dset.label_mask.sum()); by_prompt={}
        for pid in set(dset.prompt_ids):
            by_prompt[pid]=sum(int(dset.label_mask[i]) for i,p in enumerate(dset.prompt_ids) if p==pid)
        print(f'E2 {part}: {n}/{len(dset)} valid {args.trait} labels; by_prompt={by_prompt}',flush=True)
    gen=torch.Generator().manual_seed(args.seed)
    dl=lambda ds,bs,shuffle=False:DataLoader(ds,batch_size=bs,shuffle=shuffle,generator=gen if shuffle else None,
        num_workers=args.num_workers,pin_memory=(device.type=='cuda'))
    train_dl=dl(tr,args.batch_size,True);dev_dl=dl(dv,args.eval_batch_size);test_dl=dl(te,args.eval_batch_size)
    model=RubricLevelScorer(args.essay_model_name,args.dropout,args.rubric_model_name,args.cross_attn_heads,args.freeze_rubric_encoder).to(device)
    groups=[{'params':list(model.essay_encoder.parameters()),'lr':args.lr},
       {'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('essay_encoder.') and not n.startswith('rubric_encoder.')],'lr':args.match_lr},
       {'params':[p for p in model.rubric_encoder.parameters() if p.requires_grad],'lr':args.rubric_lr}]
    optimizer=torch.optim.AdamW([g for g in groups if g['params']],weight_decay=args.weight_decay)
    total_steps=max(1,math.ceil(len(train_dl)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total_steps*args.warmup_ratio),total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); best=-float('inf');bad=0;history=[]
    ckdir=os.path.join(args.output_dir,'best_checkpoint');ensure_dir(ckdir)
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);tl=[]
        for step,b in enumerate(tqdm(train_dl,desc=f'{args.trait} seed={args.seed} epoch={epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                pred=forward_batch(model,b,device)['preds']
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
                'rubric_model_name':args.rubric_model_name,'rubric_max_length':args.rubric_max_length,
                 'score_rubric_text_field':args.score_rubric_text_field,'cross_attn_heads':args.cross_attn_heads,
                 'freeze_rubric_encoder':args.freeze_rubric_encoder,
                 'max_length':args.max_length,'heldout_prompt':args.heldout_prompt,'seed':args.seed,
                'include_prompt_id_in_essay_encoder':not args.exclude_prompt_id_in_essay_encoder,'prompt_meta_used':bool(args.prompt_meta_json)},os.path.join(ckdir,'best_model.pt'))
            tok.save_pretrained(ckdir)
            rtok.save_pretrained(os.path.join(ckdir,"rubric_tokenizer"))
            save_json({'seed':args.seed,'heldout_prompt':args.heldout_prompt,'trait':args.trait,'model_architecture':ARCH,'rubric_model_name':args.rubric_model_name,
                'score_rubric_text_field':args.score_rubric_text_field},os.path.join(ckdir,'training_config.json'))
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
