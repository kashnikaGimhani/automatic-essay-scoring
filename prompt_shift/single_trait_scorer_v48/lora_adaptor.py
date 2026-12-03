#!/usr/bin/env python3
"""OA-ESR V30 BiLSTM-attention cross-prompt LoRA adaptation, safe annotations and diagnostics.

Place next to the supplied V30 BiLSTM base_aes.py, with ../utils.py in the parent directory.
Base checkpoints: base_prompt{p}/seed_{b}/best_checkpoint/{best_model.pt, tokenizer files}.
Target splits: target_splits_v3/heldout_{p}/test.tsv and seed_{s}/{fewshot_K,dev_K}.tsv.
Source base's original training is NOT rerun. Each K reloads the base checkpoint fresh.
No target test annotation is used during optimizer steps or checkpoint selection.
"""
import argparse
import copy
import glob
import json
import logging
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score, mean_squared_error, precision_recall_fscore_support, confusion_matrix
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from base_aes import (ARCH, SPECIALS, OAESR, AESDataset, AnnotationRegistry, collate,
                      losses, on_device, evaluate, norm_id, jdump, load_prompt_meta)
from utils import (TRAIT_COLUMNS, set_seed, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   denormalize_score, round_to_step)


def parse_ints(x):
    return [int(t.strip()) for t in str(x).split(',') if t.strip()]


def parse_args():
    p = argparse.ArgumentParser(description='OA-ESR V30 BiLSTM LoRA 30-run adaptation + evidence and sequence diagnostics')
    for name in ('data_path', 'split_root', 'base_root', 'output_root', 'prompt_meta_json', 'evidence_dir'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--trait', default='organization', choices=list(TRAIT_COLUMNS))
    p.add_argument('--sep', default='\t')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--seeds', default='12,22,32,42,52', help='target few-shot split seeds')
    p.add_argument('--seed', type=int, default=1001, help='first 25 adaptation runs optimizer seed')
    p.add_argument('--repeat_adaptation_seed', type=int, default=2001)
    p.add_argument('--fewshot_sizes', default='8,16,32,64')
    p.add_argument('--base_checkpoint_template', default='base_prompt{heldout_prompt}/seed_{seed}/best_checkpoint')
    p.add_argument('--dev_file_template', default='dev_{k}.tsv')
    p.add_argument('--strict_seed_match', action='store_true')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--eval_batch_size', type=int, default=1)
    p.add_argument('--grad_accum_steps', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--lr', type=float, default=5e-4, help='LoRA LR')
    p.add_argument('--alignment_lr', type=float, default=5e-4, help='non-encoder trainable components LR')
    p.add_argument('--warmup_ratio', type=float, default=0.1)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--max_grad_norm', type=float, default=1.0)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=0.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--freeze_evidence_heads', action='store_true',
                   help='encoder LoRA only; freezes all non-encoder base model components')
    p.add_argument('--regression_weight', type=float, default=None,
                   help='None inherits base checkpoint; normally 1.0')
    p.add_argument('--relevance_weight', type=float, default=None,
                   help='None inherits base checkpoint; normally 0.5')
    p.add_argument('--polarity_weight', type=float, default=None,
                   help='None inherits base checkpoint; normally 0.5')
    p.add_argument('--annotation_policy', choices=['verified','draft'], default=None,
                   help='None inherits base checkpoint policy; draft uses proposed silver labels')
    p.add_argument('--context_relevance', choices=['conditional'], default=None)
    p.add_argument('--context_polarity', choices=['include','direct_only'], default=None)
    p.add_argument('--round_step', type=float, default=1.0)
    p.add_argument('--run_diagnostics', action='store_true')
    p.add_argument('--diagnostic_shots', default='0,8,64')
    p.add_argument('--diagnostic_max_essays', type=int, default=128,
                   help='per checkpoint, fixed deterministic subset; 0=entire fixed target test')
    p.add_argument('--diagnostic_max_sentences', type=int, default=0,
                   help='0=all sentences in chosen essays')
    p.add_argument('--skip_existing', action='store_true')
    p.add_argument('--strict_validation', action='store_true')
    p.add_argument('--save_split_files', action='store_true')
    p.add_argument('--require_target_train_evidence', action='store_true',
                   help='Fail if a K-shot split has no usable sentence supervision; prevents unintended score-only adaptation')
    p.add_argument('--qwk_results_dirname', default='qwk_results_2')
    return p.parse_args()


def read_tsv(path, args):
    df = pd.read_csv(path, sep=args.sep, low_memory=False)
    for col in (args.id_col, args.prompt_col, args.text_col, args.trait):
        if col not in df: raise ValueError(f'Missing {col} in {path}')
    df[args.prompt_col] = df[args.prompt_col].map(norm_id)
    df[args.trait] = pd.to_numeric(df[args.trait], errors='coerce')
    return df


def validate_split(df, args, held, label, expected_n=None):
    if df.empty: raise ValueError(f'{label} is empty')
    if expected_n is not None and len(df) != expected_n:
        raise ValueError(f'{label} must have exactly K={expected_n} essays, has {len(df)}')
    if df[args.trait].isna().any() or df[args.text_col].isna().any():
        raise ValueError(f'{label} has missing text / Organization scores')
    if not (df[args.prompt_col] == held).all():
        raise ValueError(f'{label} contains non-target prompts')
    if df[args.id_col].map(norm_id).duplicated().any():
        raise ValueError(f'{label} has duplicate essay IDs')


def verify_data_integrity(df, original, args, label):
    source = original.set_index(original[args.id_col].map(norm_id), drop=False)
    for _, row in df.iterrows():
        eid = norm_id(row[args.id_col])
        if eid not in source.index: raise ValueError(f'{label}: essay {eid} missing from original dataset')
        src = source.loc[eid]
        if str(src[args.text_col]) != str(row[args.text_col]):
            raise ValueError(f'{label}: original text mismatch for essay {eid}')
        if norm_id(src[args.prompt_col]) != norm_id(row[args.prompt_col]):
            raise ValueError(f'{label}: prompt mismatch for essay {eid}')
        if not math.isclose(float(src[args.trait]),float(row[args.trait]),abs_tol=1e-5):
            raise ValueError(f'{label}: Organization score mismatch for essay {eid}')


def assert_disjoint(train, dev, test, args):
    ids = [set(d[args.id_col].map(norm_id)) for d in (train,dev,test)]
    for i,j in ((0,1),(0,2),(1,2)):
        overlap = ids[i] & ids[j]
        if overlap: raise ValueError(f'Fewshot train/dev/test leakage; overlap {i}/{j}: {sorted(overlap)[:5]}')


def schedule_30(bases, splits, main_seed, repeat_seed):
    if len(bases)!=5 or len(set(bases))!=5 or len(splits)!=5 or set(bases)!=set(splits):
        raise ValueError('The 30-run schedule requires five unique corresponding base and split seeds')
    if main_seed==repeat_seed: raise ValueError('Repeat adaptation seed must differ')
    out=[]
    for b in bases:
        for s in sorted(splits):
            out.append(dict(base_seed=b,split_seed=s,adaptation_seed=main_seed,is_repeat=False,phase='crossed_5x5'))
    for b in bases:
        out.append(dict(base_seed=b,split_seed=b,adaptation_seed=repeat_seed,is_repeat=True,phase='diagonal_repeat'))
    for i,row in enumerate(out,1):
        row.update(run_id=i,run_name=f'run_{i:02d}_B{row["base_seed"]}_S{row["split_seed"]}_A{row["adaptation_seed"]}')
    return out


def checkpoint_dir(args, held, b):
    return Path(args.base_root)/args.base_checkpoint_template.format(heldout_prompt=held, seed=b)


def load_base_checkpoint(bp, args, held, b):
    file=bp/'best_model.pt'
    if not file.exists(): raise FileNotFoundError(f'Missing source base checkpoint {file}')
    ck=torch.load(file,map_location='cpu')
    if ck.get('arch')!=ARCH: raise ValueError(f'Base architecture mismatch {ck.get("arch")!r}, expected {ARCH!r}')
    state=ck.get('model_state_dict',{})
    if not any(k.startswith('evidence_bilstm.') for k in state):
        raise ValueError(f'Checkpoint missing the V30 BiLSTM weights: {file}')
    if not any(k.startswith('attention_head.') for k in state):
        raise ValueError(f'Checkpoint missing the V30 attention head weights: {file}')
    base_args=ck.get('args',{})
    if not isinstance(base_args,dict): raise ValueError('Expected base checkpoint args dictionary')
    if norm_id(base_args.get('heldout_prompt'))!=held: raise ValueError(f'Base heldout prompt mismatch at {file}')
    if base_args.get('trait')!=args.trait: raise ValueError(f'Base trait mismatch at {file}')
    if int(ck.get('seed',-1))!=b:
        if args.strict_seed_match:raise ValueError(f'Base checkpoint seed mismatch at {file}')
        logging.warning('Base seed mismatch: %s',file)
    return ck


def data_args_from_base(ck,args):
    cfg=argparse.Namespace(**copy.deepcopy(ck['args']))
    # Lock every architecture and input-format choice to base checkpoint; these are not LoRA hyperparameters.
    cfg.id_col=args.id_col;cfg.prompt_col=args.prompt_col;cfg.text_col=args.text_col;cfg.trait=args.trait
    cfg.evidence_dir=args.evidence_dir
    for field in ('annotation_policy','context_relevance','context_polarity'):
        override=getattr(args,field)
        if override is not None:setattr(cfg,field,override)
    for field in ('regression_weight','relevance_weight','polarity_weight'):
        override=getattr(args,field)
        if override is not None:setattr(cfg,field,override)
    cfg.round_step=args.round_step
    cfg.strict_validation=args.strict_validation
    return cfg


def build_model(ck, cfg, tokenizer, device):
    model=InstrumentedOAESR(cfg,len(tokenizer))
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device)


def attach_lora(model,args):
    from peft import LoraConfig, TaskType, get_peft_model
    names=[v.strip() for v in args.lora_target_modules.split(',') if v.strip()]
    if not names: raise ValueError('Empty LoRA target modules')
    valid={name.rsplit('.',1)[-1] for name,module in model.encoder.named_modules() if isinstance(module,nn.Linear)}
    missing=set(names)-valid
    if missing: raise ValueError(f'LoRA target names not present in DeBERTa encoder: {missing}; found {sorted(valid)[:25]}')
    config=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,inference_mode=False,
                      r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,
                      target_modules=names,bias='none')
    model.encoder=get_peft_model(model.encoder,config)
    for p in model.parameters():p.requires_grad=False
    for n,p in model.encoder.named_parameters():
        if 'lora_' in n:p.requires_grad=True
    if not args.freeze_evidence_heads:
        for name in ('sentence_position','sentence_attention','relevance_head','polarity_head',
                     'evidence_bilstm','attention_head','evidence_norm','regression_head'):
            component=getattr(model,name)
            params=[component] if isinstance(component,nn.Parameter) else component.parameters()
            for p in params:p.requires_grad=True
    if not any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError('LoRA injection produced no trainable encoder parameters')
    if any(p.requires_grad for name,p in model.encoder.named_parameters() if 'lora_' not in name):
        raise RuntimeError('Unexpected unfrozen non-LoRA encoder weights')
    return model


def make_loader(dataset,batch_size,pad_id,workers,shuffle=False,seed=0):
    # functools.partial is pickle-safe with num_workers>0 on spawn-based systems.
    from functools import partial
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed) if shuffle else None,
                      collate_fn=partial(collate,pad_id=pad_id),num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def make_dataset(df,tok,cfg,meta,prompt_map,ranges,fallback,registry,split,diagnostics):
    return AESDataset(df,tok,cfg,meta,prompt_map,ranges,fallback,registry,split,diagnostics)


def annotation_stats(ds):
    return {'essays':len(ds),'annotated_essays':sum(it['annotation'] for it in ds.items),
            'train_file_essays':sum(it['annotation_role']=='train' for it in ds.items),
            'test_file_essays':sum(it['annotation_role']=='test' for it in ds.items),
            'relevance_labeled_sentences':sum(sum(int(v>=0) for v in it['rel']) for it in ds.items),
            'polarity_labeled_sentences':sum(sum(int(v>=0) for v in it['pol']) for it in ds.items)}


def optimizer_for(model,args):
    lora=[];heads=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('encoder.'):
            if 'lora_' not in name:raise RuntimeError(f'Unexpected unfrozen DeBERTa parameter {name}')
            lora.append(p)
        else:heads.append(p)
    groups=[{'params':lora,'lr':args.lr}]
    if heads:groups.append({'params':heads,'lr':args.alignment_lr})
    return torch.optim.AdamW(groups,weight_decay=args.weight_decay)


def train_one(model,train_loader,dev_loader,dev_ds,cfg,args,device,folder):
    optimizer=optimizer_for(model,args)
    updates=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(updates*args.warmup_ratio),updates)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-float('inf');best_epoch=0;stale=0;history=[]
    best_file=folder/'best_lora_trainable.pt'
    train_names={name for name,p in model.named_parameters() if p.requires_grad}
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True);sums=Counter()
        for step,cpu in enumerate(tqdm(train_loader,desc=f'OAESR LoRA epoch {epoch}',leave=False),1):
            batch=on_device(cpu,device)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                output=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
                total,parts=losses(output,batch,cfg)
            group_start=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            group_size=min(args.grad_accum_steps,len(train_loader)-group_start)
            scaler.scale(total/group_size).backward()
            if step%args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
            for key in ('total','score','relevance','polarity'):
                sums[key]+=parts[key]
            for key in ('relevance_supervised','polarity_supervised'):
                sums[key]+=parts[key]
        dv=evaluate(model,dev_loader,dev_ds,cfg,device)
        quality=float(dv['qwk']) if math.isfinite(float(dv['qwk'])) else -dv['losses']['score']
        entry={'epoch':epoch,'train_loss':{key:sums[key]/len(train_loader) for key in ('total','score','relevance','polarity')},
               'train_relevance_labeled_sentences':sums['relevance_supervised'],
               'train_polarity_labeled_sentences':sums['polarity_supervised'],'dev':dv}
        history.append(entry);jdump(history,folder/'training_history.json')
        logging.info('LoRA epoch %d dev QWK %.4f RMSE %.4f; rel %d pol %d',epoch,dv['qwk'],dv['rmse'],sums['relevance_supervised'],sums['polarity_supervised'])
        if best_epoch==0 or quality>best:
            best=quality;best_epoch=epoch;stale=0
            state=model.state_dict()
            saved={k:state[k].detach().cpu().clone() for k in train_names}
            if set(saved)!=train_names:raise RuntimeError('Trainable-only checkpoint name mismatch')
            torch.save({'trainable_state_dict':saved,'best_epoch':epoch,'best_dev_quality':best,
                        'trainable_params':count,'arch':ARCH,'base_checkpoint_required':True,
                        'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,'lora_dropout':args.lora_dropout},best_file)
        else:stale+=1
        if stale>=args.patience:break
    # Restore best trainable state, *not* final epoch.
    saved=torch.load(best_file,map_location='cpu')['trainable_state_dict']
    unexpected=set(saved)-set(model.state_dict())
    if unexpected:raise RuntimeError(f'Unexpected checkpoint fields {unexpected}')
    model.load_state_dict(saved,strict=False)
    restored=model.state_dict()
    for name,value in saved.items():
        if not torch.equal(restored[name].detach().cpu(),value):
            raise RuntimeError(f'Best checkpoint parameter was not restored: {name}')
    return best_epoch,best,count


def predict_and_eval(model,loader,ds,cfg,device,folder,prefix):
    met=evaluate(model,loader,ds,cfg,device,
                 save_predictions=folder/f'{prefix}_predictions.csv',
                 save_sentences=folder/f'{prefix}_sentence_predictions.csv')
    jdump(met,folder/f'{prefix}_metrics.json')
    return met


class InstrumentedOAESR(OAESR):
    """EXACT V30 forward pipeline with diagnostic interventions; no new parameters.

    Diagnostics run only in eval mode and hold upstream representations fixed.
    The unmodified forward path must numerically match OAESR.forward.
    """
    def score_from_context(self, contextual, sentence_mask, intervention='normal', return_details=False):
        b,n,h=contextual.shape
        mask=sentence_mask.float()
        rel_logits=self.relevance_head(contextual).squeeze(-1)
        pol_logits=self.polarity_head(contextual).float()
        rel=torch.sigmoid(rel_logits).float()*mask
        pol=F.softmax(pol_logits,dim=-1)
        # V30: indices [NONE, POSITIVE, NEGATIVE, MIXED].
        feature_rel=rel
        feature_pol=pol
        if intervention=='uniform_relevance':
            feature_rel=mask*.5
        elif intervention=='uniform_polarity':
            feature_pol=torch.full_like(pol,.25)
        elif intervention=='swap_positive_negative':
            feature_pol=pol[...,[0,2,1,3]]
        elif intervention=='neutralize_bilstm_features':
            feature_rel=mask*.5
            feature_pol=torch.full_like(pol,.25)
        elif intervention=='neutralize_relevance_bilstm':
            feature_rel=mask*.5
        elif intervention=='neutralize_polarity_bilstm':
            feature_pol=torch.full_like(pol,.25)
        valid={'normal','uniform_relevance','uniform_polarity','swap_positive_negative',
               'neutralize_bilstm_features','neutralize_relevance_bilstm',
               'neutralize_polarity_bilstm','zero_stats','zero_relevance_stat',
               'zero_polarity_stats','zero_pooled','mean_pool','uniform_attention',
               'reverse_bilstm_order','shuffle_bilstm_order','zero_bilstm_states',
               'drop_top_attention'}
        if intervention not in valid:raise ValueError('Unknown V30 intervention: '+intervention)
        # Decouple input-feature interventions from statistic-only ablations:
        # The statistics remain baseline for all BiLSTM-feature interventions.
        features=torch.cat([contextual.float(),feature_rel.unsqueeze(-1),feature_pol],dim=-1)
        if intervention in ('reverse_bilstm_order','shuffle_bilstm_order'):
            reordered=features.clone()
            for i in range(b):
                length=int(sentence_mask[i].sum())
                if intervention=='reverse_bilstm_order':perm=torch.arange(length-1,-1,-1,device=features.device)
                else:
                    gen=torch.Generator(device='cpu');gen.manual_seed(42771+length)
                    perm=torch.randperm(length,generator=gen).to(features.device)
                reordered[i,:length]=features[i,perm]
            features=reordered
        lengths=sentence_mask.long().sum(1)
        if bool((lengths<1).any()):raise ValueError('At least one sentence needed for packed BiLSTM')
        packed=torch.nn.utils.rnn.pack_padded_sequence(features,lengths.cpu(),batch_first=True,enforce_sorted=False)
        packed_out,_=self.evidence_bilstm(packed)
        states,_=torch.nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=n)
        states=self.bilstm_dropout(states)
        if intervention=='zero_bilstm_states':states=torch.zeros_like(states)
        att_logits=self.attention_head(states).squeeze(-1)
        att_logits=att_logits.masked_fill(~sentence_mask,torch.finfo(att_logits.dtype).min)
        alpha=F.softmax(att_logits,dim=-1)*mask
        alpha=alpha/alpha.sum(-1,keepdim=True).clamp_min(1e-12)
        if intervention in ('mean_pool','uniform_attention'):
            alpha=mask/mask.sum(-1,keepdim=True).clamp_min(1)
        elif intervention=='drop_top_attention':
            alpha=alpha.clone()
            # For single-sentence essays there is no alternative to that sentence.
            for i in range(b):
                if int(lengths[i])>1:alpha[i,int(alpha[i].argmax())]=0.
            alpha=alpha/alpha.sum(-1,keepdim=True).clamp_min(1e-12)
        pooled=(alpha.unsqueeze(-1)*states).sum(dim=1)
        if intervention=='zero_pooled':pooled=torch.zeros_like(pooled)
        normalized=self.evidence_norm(pooled)
        total_rel=rel.sum(dim=1,keepdim=True)
        class_mass=(rel.unsqueeze(-1)*pol).sum(dim=1)
        raw_mass=torch.cat([total_rel,class_mass],dim=-1)
        stats=torch.log1p(raw_mass)
        if intervention=='zero_stats':stats=torch.zeros_like(stats)
        elif intervention=='zero_relevance_stat':
            stats=torch.cat([torch.zeros_like(stats[:,:1]),stats[:,1:]],dim=-1)
        elif intervention=='zero_polarity_stats':
            stats=torch.cat([stats[:,:1],torch.zeros_like(stats[:,1:])],dim=-1)
        reg_input=torch.cat([normalized,stats],dim=-1)
        pred=torch.sigmoid(self.regression_head(reg_input).float())
        out={'preds':pred,'rel_logits':rel_logits,'rel_probs':rel,
             'pol_logits':pol_logits,'pol_probs':pol,'evidence_stats':stats,
             'pooled_evidence':pooled,'attention_weights':alpha,
             'sentence_features':features,'bilstm_sentence_states':states}
        if return_details:
            out.update(contextual_sentence=contextual,raw_evidence_masses=raw_mass,
                       normalized_content=normalized,regression_input=reg_input)
        return out

    def forward(self,input_ids,attention_mask,sentence_positions,sentence_mask,
                intervention='normal',return_details=False):
        b,nw,_=input_ids.shape;h=self.encoder.config.hidden_size;device=input_ids.device
        sentence=torch.zeros((b,sentence_mask.shape[1],h),device=device,dtype=torch.float32)
        for w in range(nw):
            active=attention_mask[:,w,:].any(dim=-1)
            if not bool(active.any()):continue
            idx=active.nonzero(as_tuple=True)[0]
            states=self.encoder(input_ids=input_ids[idx,w,:],attention_mask=attention_mask[idx,w,:]).last_hidden_state
            positions=sentence_positions[idx,w,:]
            exists=positions>=0
            if not bool(exists.any()):continue
            row,col=exists.nonzero(as_tuple=True)
            sentence=sentence.index_put((idx[row],col),states[row,positions[row,col]].float(),accumulate=False)
        n=sentence.shape[1]
        if n>self.sentence_position.num_embeddings:raise ValueError(f'Too many sentences: {n}')
        contextual=sentence+self.sentence_position(torch.arange(n,device=device)).unsqueeze(0)
        contextual=self.sentence_attention(contextual,src_key_padding_mask=~sentence_mask)
        out=self.score_from_context(contextual,sentence_mask,intervention,return_details)
        if return_details:out['sentence_pre']=sentence
        return out


def qwk_rmse(gold,pred,round_step):
    gold=np.asarray(gold,dtype=float);pred=np.asarray(pred,dtype=float)
    if not len(gold):return {'n':0,'qwk':None,'rmse':None,'mae':None,'bias':None,'within_one':None,'exact':None}
    qwk=float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(set(gold))>1 else float('nan')
    return {'n':len(gold),'qwk':qwk,'rmse':float(np.sqrt(np.mean((pred-gold)**2))),
            'mae':float(np.mean(abs(pred-gold))),'bias':float(np.mean(pred-gold)),
            'within_one':float(np.mean(abs(pred-gold)<=round_step+1e-6)),
            'exact':float(np.mean(abs(pred-gold)<1e-6))}


def safe_corr(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    ok=np.isfinite(a)&np.isfinite(b);a=a[ok];b=b[ok]
    if len(a)<3 or np.std(a)<1e-10 or np.std(b)<1e-10:return float('nan')
    return float(np.corrcoef(a,b)[0,1])


def cosine(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/denom) if denom>1e-10 else float('nan')


def diagnostic_subset(ds,n):
    """Deterministic identical evaluation examples for the 0-shot and adapted runs."""
    if n<=0 or len(ds)<=n:return ds
    rng=np.random.RandomState(42771)
    ids=np.sort(rng.choice(len(ds),size=n,replace=False))
    new=copy.copy(ds)
    new.items=[copy.copy(ds.items[int(i)]) for i in ids]
    for k,it in enumerate(new.items):it['idx']=k
    new.df=ds.df.iloc[ids].reset_index(drop=True)
    return new


def diagnose(model,ds,cfg,args,device,path,identity,reference=None):
    """Fixed-test-only probes. Never used for optimizer or checkpoint selection.

    Intervention deltas are sensitivity/OOD probes, not automatic causal attribution.
    All alternative paths use the SAME upstream contextual sentence states.
    """
    path.mkdir(parents=True,exist_ok=True)
    ds=diagnostic_subset(ds,args.diagnostic_max_essays)
    loader=make_loader(ds,1,ds.tok.pad_token_id,0)
    model.eval()
    if reference is not None:reference.eval()
    interventions=('normal','neutralize_bilstm_features','neutralize_relevance_bilstm',
                   'neutralize_polarity_bilstm','uniform_relevance','uniform_polarity',
                   'swap_positive_negative','zero_stats','zero_relevance_stat',
                   'zero_polarity_stats','zero_pooled','mean_pool',
                   'reverse_bilstm_order','shuffle_bilstm_order',
                   'zero_bilstm_states','drop_top_attention')
    metric_rows=[];essay_rows=[];sentence_rows=[];shift_rows=[]
    vector_sets=defaultdict(list);gold_values=[]
    with torch.no_grad():
        for cpu in tqdm(loader,desc='V30 evidence/sequence diagnostics',leave=False):
            batch=on_device(cpu,device)
            item=ds.items[cpu['idx'][0]];eid=item['essay_id'];lo,hi=item['range']
            inputs=[batch[x] for x in ('input_ids','attention_mask','sentence_positions','sentence_mask')]
            out=model(*inputs,return_details=True)
            contextual=out['contextual_sentence'];sentence_mask=batch['sentence_mask']
            baseline=float(out['preds'][0,0]);baseline_raw=float(denormalize_score(baseline,lo,hi))
            valid=sentence_mask[0].cpu().numpy().astype(bool)
            rel=out['rel_probs'][0].detach().cpu().numpy()[valid]
            pol=out['pol_probs'][0].detach().cpu().numpy()[valid]
            alpha=out['attention_weights'][0].detach().cpu().numpy()[valid]
            pre=out['sentence_pre'][0].detach().cpu().numpy()[valid]
            ctx=contextual[0].detach().cpu().numpy()[valid]
            feats=out['sentence_features'][0].detach().cpu().numpy()[valid]
            states=out['bilstm_sentence_states'][0].detach().cpu().numpy()[valid]
            stats=out['evidence_stats'][0].detach().cpu().numpy()
            raw_masses=out['raw_evidence_masses'][0].detach().cpu().numpy()
            if not np.isclose(raw_masses[0],raw_masses[1:].sum(),atol=1e-4):
                raise RuntimeError(f'Five-stat mass identity violated for essay {eid}')
            pol_entropy=-(pol*np.log(np.maximum(pol,1e-9))).sum(-1)
            att_entropy=float(-(alpha*np.log(np.maximum(alpha,1e-9))).sum())
            essay_rows.append({**identity,'essay_id':eid,'gold':item['gold'],
                               'normalized_gold':item['label'],'prediction':float(np.clip(round_to_step(baseline_raw,args.round_step),lo,hi)),
                               'raw_prediction':baseline_raw,'sentence_count':len(rel),
                               'annotation_found':item['annotation'],'annotation_file_role':item['annotation_role'],
                               'relevance_mean':float(rel.mean()),'relevance_std':float(rel.std()),
                               'positive_relevance_rate':float((rel>=.5).mean()),
                               'polarity_entropy_mean':float(pol_entropy.mean()),
                               'attention_entropy':att_entropy,
                               'attention_max':float(alpha.max()),'attention_effective_sentences':float(np.exp(att_entropy)),
                               'attention_relevance_corr':safe_corr(alpha,rel),
                               'attention_negative_corr':safe_corr(alpha,pol[:,2]),
                               'pre_sentence_norm_mean':float(np.linalg.norm(pre,axis=1).mean()),
                               'contextual_norm_mean':float(np.linalg.norm(ctx,axis=1).mean()),
                               'bilstm_norm_mean':float(np.linalg.norm(states,axis=1).mean()),
                               'pooled_norm':float(np.linalg.norm(out['pooled_evidence'][0].detach().cpu().numpy())),
                               'regression_input_norm':float(np.linalg.norm(out['regression_input'][0].detach().cpu().numpy())),
                               'raw_relevance_mass':float(raw_masses[0]),
                               'raw_none_mass':float(raw_masses[1]),'raw_positive_mass':float(raw_masses[2]),
                               'raw_negative_mass':float(raw_masses[3]),'raw_mixed_mass':float(raw_masses[4]),
                               'log_relevance_mass':float(stats[0]),'log_none_mass':float(stats[1]),
                               'log_positive_mass':float(stats[2]),'log_negative_mass':float(stats[3]),
                               'log_mixed_mass':float(stats[4])})
            for key,value in [('contextual',ctx.mean(axis=0)),('bilstm',states.mean(axis=0)),
                              ('pooled',out['pooled_evidence'][0].detach().cpu().numpy()),
                              ('regression_input',out['regression_input'][0].detach().cpu().numpy()),('stats',stats)]:
                vector_sets[key].append(value)
            gold_values.append(item['gold'])
            for intervention in interventions:
                if intervention=='normal':p=baseline
                else:
                    p=float(model.score_from_context(contextual,sentence_mask,intervention=intervention)['preds'][0,0])
                raw=float(denormalize_score(p,lo,hi))
                rounded=float(np.clip(round_to_step(raw,args.round_step),lo,hi))
                metric_rows.append({**identity,'essay_id':eid,'condition':intervention,
                                    'gold':item['gold'],'raw_prediction':raw,'prediction':rounded,
                                    'delta_raw_vs_normal':raw-baseline_raw})
            if reference is not None:
                r_out=reference(*inputs,return_details=True)
                r_pre=r_out['sentence_pre'][0].detach().cpu().numpy()[valid]
                r_ctx=r_out['contextual_sentence'][0].detach().cpu().numpy()[valid]
                r_feats=r_out['sentence_features'][0].detach().cpu().numpy()[valid]
                r_state=r_out['bilstm_sentence_states'][0].detach().cpu().numpy()[valid]
                r_alpha=r_out['attention_weights'][0].detach().cpu().numpy()[valid]
                shift_rows.append({**identity,'essay_id':eid,
                    'pre_sentence_cosine':float(np.nanmean([cosine(a,b) for a,b in zip(pre,r_pre)])),
                    'context_sentence_cosine':float(np.nanmean([cosine(a,b) for a,b in zip(ctx,r_ctx)])),
                    'concatenated_features_cosine':float(np.nanmean([cosine(a,b) for a,b in zip(feats,r_feats)])),
                    'bilstm_states_cosine':float(np.nanmean([cosine(a,b) for a,b in zip(states,r_state)])),
                    'pooled_cosine':cosine(out['pooled_evidence'][0].detach().cpu().numpy(),
                                           r_out['pooled_evidence'][0].detach().cpu().numpy()),
                    'regression_input_cosine':cosine(out['regression_input'][0].detach().cpu().numpy(),
                                                     r_out['regression_input'][0].detach().cpu().numpy()),
                    'relevance_probability_mae':float(np.abs(rel-r_out['rel_probs'][0].detach().cpu().numpy()[valid]).mean()),
                    'polarity_probability_l1_mean':float(np.abs(pol-r_out['pol_probs'][0].detach().cpu().numpy()[valid]).sum(-1).mean()),
                    'attention_weight_l1':float(np.abs(alpha-r_alpha).sum()),
                    'normalized_prediction_change':float(baseline-r_out['preds'][0,0])})
            limit=args.diagnostic_max_sentences or len(rel)
            for j,s in enumerate(item['sentences'][:limit]):
                if not valid[j]:continue
                annotation=s.get('annotation') or {}
                rt=int(item['rel'][j]);pt=int(item['pol'][j])
                sentence_rows.append({**identity,'essay_id':eid,'sentence_id':j,'gold_essay_score':item['gold'],
                    'sentence_text':s['text'],'annotation_label':annotation.get('proposed_label'),
                    'annotation_polarity':annotation.get('organization_polarity'),
                    'relevance_target':rt if rt>=0 else None,'polarity_target':pt if pt>=0 else None,
                    'relevance_prob':float(rel[j]),'none_prob':float(pol[j,0]),
                    'positive_prob':float(pol[j,1]),'negative_prob':float(pol[j,2]),
                    'mixed_prob':float(pol[j,3]),'polarity_pred':int(pol[j].argmax()),
                    'attention_weight':float(alpha[j]),'polarity_entropy':float(pol_entropy[j]),
                    'contextual_norm':float(np.linalg.norm(ctx[j])),
                    'bilstm_norm':float(np.linalg.norm(states[j])),
                    'contextual_to_bilstm_cosine':cosine(ctx[j],states[j]),
                    'predicted_relevance_weighted_none':float(rel[j]*pol[j,0]),
                    'predicted_relevance_weighted_positive':float(rel[j]*pol[j,1]),
                    'predicted_relevance_weighted_negative':float(rel[j]*pol[j,2]),
                    'predicted_relevance_weighted_mixed':float(rel[j]*pol[j,3])})
    frame=pd.DataFrame(metric_rows);essays=pd.DataFrame(essay_rows);sentences=pd.DataFrame(sentence_rows)
    frame.to_csv(path/'prediction_interventions_essay.csv',index=False)
    essays.to_csv(path/'evidence_geometry_essay.csv',index=False)
    sentences.to_csv(path/'sentence_head_probes.csv',index=False)
    pd.DataFrame(shift_rows).to_csv(path/'base_vs_adapt_representation_shift.csv',index=False)
    intervention_rows=[]
    baseline_df=frame[frame.condition=='normal'].set_index('essay_id')
    for condition,group in frame.groupby('condition',sort=True):
        m=qwk_rmse(group.gold,group.prediction,args.round_step)
        reindexed=group.set_index('essay_id').loc[baseline_df.index]
        delta=(reindexed.raw_prediction-baseline_df.raw_prediction).to_numpy()
        intervention_rows.append({**identity,'condition':condition,**m,
            'mean_abs_raw_prediction_shift':float(np.abs(delta).mean()),
            'fraction_rounded_prediction_changed':float((reindexed.prediction!=baseline_df.prediction).mean()),
            'mean_signed_raw_prediction_shift':float(delta.mean())})
    pd.DataFrame(intervention_rows).to_csv(path/'prediction_interventions.csv',index=False)
    geometry_rows=[]
    for name,vectors in vector_sets.items():
        groups=defaultdict(list)
        for y,vec in zip(gold_values,vectors):groups[float(y)].append(vec)
        centers={k:np.mean(v,axis=0) for k,v in groups.items()}
        for a in sorted(centers):
            for b in sorted(centers):
                if b<=a:continue
                geometry_rows.append({**identity,'representation':name,'gold_a':a,'gold_b':b,
                    'gold_gap':b-a,'cosine':cosine(centers[a],centers[b]),
                    'euclidean':float(np.linalg.norm(centers[a]-centers[b])),
                    'count_a':len(groups[a]),'count_b':len(groups[b])})
    pd.DataFrame(geometry_rows).to_csv(path/'representation_gold_centroid_pairs.csv',index=False)
    if len(essays):
        calibration=essays.groupby('gold',dropna=False).agg(n=('essay_id','size'),
            mean_prediction=('prediction','mean'),mean_raw_prediction=('raw_prediction','mean'),
            mean_relevance_mass=('raw_relevance_mass','mean'),
            mean_positive_mass=('raw_positive_mass','mean'),
            mean_negative_mass=('raw_negative_mass','mean')).reset_index()
        calibration['mean_score_bias']=calibration.mean_raw_prediction-calibration.gold
        for k,v in identity.items():calibration[k]=v
        calibration.to_csv(path/'calibration_by_gold.csv',index=False)
    relset=sentences[sentences.relevance_target.notna()]
    polset=sentences[sentences.polarity_target.notna()]
    rel_f1=(float(precision_recall_fscore_support(relset.relevance_target.astype(int),
        (relset.relevance_prob>=cfg.relevance_threshold).astype(int),labels=[0,1],
        average='binary',zero_division=0)[2]) if len(relset) else None)
    pol_f1=(float(precision_recall_fscore_support(polset.polarity_target.astype(int),
        polset.polarity_pred.astype(int),labels=[0,1,2,3],
        average='macro',zero_division=0)[2]) if len(polset) else None)
    confusion={'labels':['NONE','POSITIVE','NEGATIVE','MIXED'],
        'matrix':confusion_matrix(polset.polarity_target.astype(int),
                                  polset.polarity_pred.astype(int),labels=[0,1,2,3]).tolist()} if len(polset) else None
    if len(polset):
        prec,rec,f,support=precision_recall_fscore_support(polset.polarity_target.astype(int),
            polset.polarity_pred.astype(int),labels=[0,1,2,3],zero_division=0)
        per_class={name:{'precision':float(prec[j]),'recall':float(rec[j]),'f1':float(f[j]),
                         'support':int(support[j])} for j,name in enumerate(['NONE','POSITIVE','NEGATIVE','MIXED'])}
    else:per_class={}
    # Attention is not causal evidence; compare label groups descriptively.
    grouped_attention=(sentences.groupby('annotation_label',dropna=False)['attention_weight']
                       .agg(['mean','std','count']).reset_index() if len(sentences) else pd.DataFrame())
    grouped_attention.to_csv(path/'attention_by_annotation_label.csv',index=False)
    by_class=(sentences.groupby('annotation_polarity',dropna=False)['attention_weight']
              .agg(['mean','std','count']).reset_index() if len(sentences) else pd.DataFrame())
    by_class.to_csv(path/'attention_by_polarity.csv',index=False)
    summary={**identity,'n_diagnostic_essays':len(essays),
             'n_labeled_relevance_sentences':len(relset),'n_labeled_polarity_sentences':len(polset),
             'relevance_f1':rel_f1,'polarity_macro_f1':pol_f1,
             'polarity_confusion':confusion,'polarity_per_class':per_class,
             'relevance_target_positive_count':int((relset.relevance_target==1).sum()),
             'relevance_target_negative_count':int((relset.relevance_target==0).sum()),
             'polarity_target_counts':{name:int((polset.polarity_target==j).sum())
                                       for j,name in enumerate(['NONE','POSITIVE','NEGATIVE','MIXED'])},
             'evidence_gold_correlations':{field:safe_corr(essays.gold,essays[field])
                 for field in ('raw_relevance_mass','raw_none_mass','raw_positive_mass','raw_negative_mass',
                               'raw_mixed_mass','attention_entropy','attention_max','bilstm_norm_mean','pooled_norm')},
             'intervention_summaries':{row['condition']:{'mean_abs_raw_prediction_shift':row['mean_abs_raw_prediction_shift'],
                 'fraction_rounded_prediction_changed':row['fraction_rounded_prediction_changed'],
                 'qwk':row['qwk'],'rmse':row['rmse']} for row in intervention_rows},
             'notes':['All annotations in this diagnostic set are evaluation-only.',
                      'BiLSTM/sequence probes change post-Transformer features, not original essay text.',
                      'Order interventions isolate BiLSTM order sensitivity while holding DeBERTa and first sentence Transformer fixed.',
                      'Predicted relevance/polarity features are not gold labels.',
                      'Attention weights and intervention sensitivity do not alone establish causal faithfulness.',
                      'Score-level geometry uses test gold scores for descriptive analysis only.']}
    if len(shift_rows):
        shift=pd.DataFrame(shift_rows)
        summary['mean_base_vs_adapt_shift']={k:float(shift[k].mean()) for k in shift.columns
             if k.endswith('_cosine') or k.endswith('_mae') or k.endswith('_mean') or
             k in ('polarity_probability_l1_mean','attention_weight_l1','normalized_prediction_change')}
    jdump(summary,path/'diagnostic_summary.json')
    return summary


def rebuild_aggregates(root,results_dirname,shots):
    root=Path(root);agg=root/'diagnostics_aggregate';agg.mkdir(parents=True,exist_ok=True)
    for name in ('prediction_interventions','calibration_by_gold','evidence_geometry_essay','sentence_head_probes',
                 'base_vs_adapt_representation_shift','representation_gold_centroid_pairs',
                 'attention_by_annotation_label','attention_by_polarity'):
        paths=sorted(root.glob(f'heldout_*/**/diagnostics/{name}.csv'))
        frames=[]
        for path in paths:
            try:
                frame=pd.read_csv(path)
                if len(frame):frames.append(frame)
            except (OSError,pd.errors.EmptyDataError):pass
        if not frames:continue
        df=pd.concat(frames,ignore_index=True)
        df.to_csv(agg/f'{name}_all_runs.csv',index=False)
        group=[c for c in ('heldout_prompt','fewshot_k','condition','gold_gap','gold_a','gold_b',
                           'annotation_label','annotation_polarity','relevance_target','polarity_target') if c in df]
        numerical=[c for c in df.select_dtypes(include=[np.number]).columns
                   if c not in group and c not in ('essay_id','sentence_id','run_id','base_seed','split_seed','adaptation_seed','gold','gold_essay_score','prediction','raw_prediction','normalized_gold','normalized_prediction')]
        if group and numerical:
            out=df.groupby(group,dropna=False)[numerical].agg(['mean','std','count']).reset_index()
            out.columns=['_'.join(str(v) for v in c if v) if isinstance(c,tuple) else c for c in out.columns]
            out.to_csv(agg/f'{name}_aggregate.csv',index=False)
    paths=sorted(root.glob('heldout_*/**/diagnostics/diagnostic_summary.json'))
    records=[]
    for file in paths:
        try:
            with file.open() as f:obj=json.load(f)
            obj={k:v for k,v in obj.items() if not isinstance(v,dict)}
            records.append(obj)
        except (OSError,ValueError):pass
    if records:
        frame=pd.DataFrame(records)
        keys=[c for c in ('heldout_prompt','fewshot_k') if c in frame]
        if keys:
            frame.to_csv(agg/'diagnostic_summaries_all_runs.csv',index=False)
            cols=[c for c in frame.select_dtypes(include=[np.number]).columns
                  if c not in ('fewshot_k','base_seed','split_seed','adaptation_seed','run_id')]
            if cols:
                out=frame.groupby(keys,dropna=False)[cols].agg(['mean','std','count']).reset_index()
                out.columns=['_'.join(str(v) for v in c if v) if isinstance(c,tuple) else c for c in out.columns]
                out.to_csv(agg/'diagnostic_summaries_aggregate.csv',index=False)
    # Zero-shot written once per base seed. Not inflated to 30 independent trials.
    records=[]
    for path in sorted(root.glob('heldout_*/**/zero_shot_test_metrics.json')):
        if 'zero_base_seed_' not in str(path):continue
        try:
            obj=json.loads(path.read_text());m=re.search(r'heldout_(\d+)',str(path));b=re.search(r'zero_base_seed_(\d+)',str(path))
            if m and b:records.append({'heldout_prompt':m.group(1),'fewshot_k':0,'base_seed':int(b.group(1)),
                                      'qwk':obj['qwk'],'rmse':obj['rmse'],'n':obj['n']})
        except (ValueError,OSError,KeyError):pass
    for path in sorted(root.glob('heldout_*/run_*/k_*/final_test_metrics.json')):
        try:
            obj=json.loads(path.read_text());m=re.search(r'heldout_(\d+)',str(path));k=re.search(r'/k_(\d+)',str(path));
            if m and k:
                run=re.search(r'run_(\d+)_B(\d+)_S(\d+)_A(\d+)',str(path))
                if run:records.append({'heldout_prompt':m.group(1),'fewshot_k':int(k.group(1)),
                                       'run_id':int(run.group(1)),'base_seed':int(run.group(2)),
                                       'split_seed':int(run.group(3)),'adaptation_seed':int(run.group(4)),
                                       'qwk':obj['qwk'],'rmse':obj['rmse'],'n':obj['n']})
        except (ValueError,OSError,KeyError):pass
    if records:
        qdir=root/results_dirname;qdir.mkdir(exist_ok=True)
        frame=pd.DataFrame(records);frame.to_csv(qdir/'all_test_metrics_by_repeat.csv',index=False)
        out=frame.groupby(['heldout_prompt','fewshot_k'])[['qwk','rmse']].agg(['mean','std','count']).reset_index()
        out.columns=['_'.join(str(v) for v in c if v) if isinstance(c,tuple) else c for c in out.columns]
        out.to_csv(qdir/'test_metrics_aggregate.csv',index=False)
    jdump({'notes':[
          'K=0 includes five unique source base checkpoints, not 30 repeated zero-shot measurements.',
          'Each K starts from the same original source checkpoint, never from the prior K.',
          'Diagnostics use the same deterministic subset of the fixed target test.',
          'Train/dev evidence comes only from target train_annotated. Test evidence only from target test_annotated.',
          'BiLSTM order interventions hold upstream contextual features fixed and are not full essay-shuffle interventions.',
          'Attention and feature interventions indicate sensitivity, not causal proof.']},
          agg/'README.json')


def main():
    args=parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if (args.grad_accum_steps<1 or args.num_epochs<1 or args.patience<1 or args.lora_r<1
            or args.batch_size<1 or args.eval_batch_size<1 or args.lora_alpha<1
            or args.num_workers<0 or not 0<=args.lora_dropout<1):
        raise ValueError('Invalid batch, training, LoRA, or worker configuration')
    if args.diagnostic_max_essays<0 or args.diagnostic_max_sentences<0:
        raise ValueError('Diagnostic caps must be >=0')
    bases=parse_ints(args.base_seeds);splits=parse_ints(args.seeds)
    ks=sorted(set(parse_ints(args.fewshot_sizes)))
    if not ks or any(k<1 for k in ks):raise ValueError('Fewshot sizes must be positive')
    shots=set(parse_ints(args.diagnostic_shots))
    if not shots.issubset(set(ks)|{0}):raise ValueError('Diagnostic K must be 0 or in fewshot_sizes')
    runs=schedule_30(bases,splits,args.seed,args.repeat_adaptation_seed)
    root=Path(args.output_root);root.mkdir(parents=True,exist_ok=True)
    original=read_tsv(args.data_path,args)
    if original[args.id_col].map(norm_id).duplicated().any():raise ValueError('Original TSV has duplicate essay IDs')
    original=original[original[args.trait].notna() & original[args.text_col].notna()].reset_index(drop=True)
    with open(args.prompt_meta_json,encoding='utf-8') as f:raw=json.load(f)
    meta={norm_id(k):v for k,v in raw.get('prompts',raw).items()}
    prompt_map={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(original,[args.trait])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info('Device: %s; target annotation directory: %s',device,args.evidence_dir)
    for held in [norm_id(v) for v in args.heldout_prompts.split(',') if v.strip()]:
        held_root=root/f'heldout_{held}';held_root.mkdir(parents=True,exist_ok=True)
        splitroot=Path(args.split_root)/f'heldout_{held}'
        fixed=read_tsv(splitroot/'test.tsv',args)
        validate_split(fixed,args,held,'fixed target test')
        verify_data_integrity(fixed,original,args,'fixed target test')
        base_cps={}
        for b in bases:
            bp=checkpoint_dir(args,held,b)
            base_cps[b]=(bp,load_base_checkpoint(bp,args,held,b))
        base_cfg=data_args_from_base(base_cps[bases[0]][1],args)
        # Shared annotation data is validated against original TSV and uses P1/P2/... direct folders.
        registry=AnnotationRegistry(original,base_cfg,held_root)
        pd.DataFrame(runs).to_csv(held_root/'run_schedule_30.csv',index=False)
        logging.info('Annotation registry: %d accepted role entries, %d source validation issues',
                     sum(not v['conflict'] for v in registry.by_id.values()),len(registry.events))
        zero_metrics={}
        for run in runs:
            b=run['base_seed'];s=run['split_seed']
            bp,ck=base_cps[b]
            cfg=data_args_from_base(ck,args)
            # Base checkpoints must agree on encoding configuration. Never silently switch it.
            for name in ('max_length','max_windows','max_sentence_positions','trait_description',
                         'sentence_heads','sentence_layers','sentence_ffn','essay_model_name','dropout'):
                if getattr(cfg,name)!=getattr(base_cfg,name):
                    raise ValueError(f'Inconsistent base input architecture across seeds: {name}')
            tok=AutoTokenizer.from_pretrained(bp,use_fast=True)
            special_ids=[tok.convert_tokens_to_ids(t) for t in SPECIALS]
            if any(v is None or v==tok.unk_token_id for v in special_ids) or len(set(special_ids))!=len(SPECIALS):
                raise ValueError(f'Missing or duplicated custom [PROMPT]/[TRAIT]/[ESSAY]/[SPAN] token in {bp}')
            run_dir=held_root/run['run_name'];run_dir.mkdir(exist_ok=True)
            diagnostics=[]
            ds_test=make_dataset(fixed,tok,cfg,meta,prompt_map,ranges,fallback,registry,'target_test',diagnostics)
            test_ld=make_loader(ds_test,args.eval_batch_size,tok.pad_token_id,args.num_workers)
            if b not in zero_metrics:
                zdir=held_root/f'zero_base_seed_{b}';zdir.mkdir(exist_ok=True)
                set_seed(b)
                zero_model=build_model(ck,cfg,tok,device)
                zero_metrics[b]=predict_and_eval(zero_model,test_ld,ds_test,cfg,device,zdir,'zero_shot_test')
                if args.run_diagnostics and 0 in shots:
                    ddir=zdir/'diagnostics'
                    identity={'heldout_prompt':held,'fewshot_k':0,'base_seed':b,'split_seed':b,
                              'adaptation_seed':0,'run_id':0,'stage':'zero_shot'}
                    diagnose(zero_model,ds_test,cfg,args,device,ddir,identity)
                del zero_model
                if device.type=='cuda':torch.cuda.empty_cache()
            jdump(zero_metrics[b],run_dir/'zero_shot_test_metrics.json')
            for k in ks:
                kd=run_dir/f'k_{k}';kd.mkdir(exist_ok=True)
                diag_required=args.run_diagnostics and k in shots
                done=all((kd/name).is_file() for name in (
                    'final_test_metrics.json','final_test_predictions.csv','final_dev_metrics.json',
                    'training_history.json','best_lora_trainable.pt','run_config.json'))
                if diag_required:
                    done=done and all((kd/'diagnostics'/name).is_file() for name in (
                        'diagnostic_summary.json','prediction_interventions.csv',
                        'prediction_interventions_essay.csv','evidence_geometry_essay.csv',
                        'sentence_head_probes.csv','base_vs_adapt_representation_shift.csv',
                        'representation_gold_centroid_pairs.csv','attention_by_annotation_label.csv',
                         'attention_by_polarity.csv','calibration_by_gold.csv'))
                if args.skip_existing and done:
                    logging.info('Skip completed %s',kd)
                    continue
                trainpath=splitroot/f'seed_{s}'/f'fewshot_{k}.tsv'
                devpath=splitroot/f'seed_{s}'/args.dev_file_template.format(k=k)
                train_df=read_tsv(trainpath,args);dev_df=read_tsv(devpath,args)
                validate_split(train_df,args,held,f'target fewshot K={k}',k)
                validate_split(dev_df,args,held,f'target dev K={k}')
                assert_disjoint(train_df,dev_df,fixed,args)
                verify_data_integrity(train_df,original,args,'fewshot train')
                verify_data_integrity(dev_df,original,args,'fewshot dev')
                # Critical split policy: target train_annotated is ONLY source of K-shot labels;
                # target test_annotated is NEVER attached to train/dev, even if file overlaps.
                ds_train=make_dataset(train_df,tok,cfg,meta,prompt_map,ranges,fallback,registry,'target_train',diagnostics)
                ds_dev=make_dataset(dev_df,tok,cfg,meta,prompt_map,ranges,fallback,registry,'target_train',diagnostics)
                coverage={'heldout_prompt':held,'base_seed':b,'split_seed':s,'fewshot_k':k,
                          'annotation_policy':cfg.annotation_policy,
                          'fewshot_train':annotation_stats(ds_train),
                          'fewshot_dev':annotation_stats(ds_dev),
                          'fixed_target_test':annotation_stats(ds_test),
                          'target_test_annotation_used_for_training':False}
                jdump(coverage,kd/'annotation_split_coverage.json')
                n_rel=coverage['fewshot_train']['relevance_labeled_sentences']
                n_pol=coverage['fewshot_train']['polarity_labeled_sentences']
                if n_rel+n_pol==0:
                    msg=(f'Run {run["run_id"]} K={k}: zero target TRAIN evidence labels; '
                         f'adaptation will use score MSE only. Check P{held}/train_annotated.json, '
                         '--annotation_policy and validation logs.')
                    if args.require_target_train_evidence:raise ValueError(msg)
                    logging.warning(msg)
                logging.info('Run %02d K=%d | target train annotation %s | target test annotation %s',
                             run['run_id'],k,coverage['fewshot_train'],coverage['fixed_target_test'])
                if args.save_split_files:
                    sp=kd/'splits';sp.mkdir(exist_ok=True)
                    train_df.to_csv(sp/'fewshot_train.tsv',sep=args.sep,index=False)
                    dev_df.to_csv(sp/'fewshot_dev.tsv',sep=args.sep,index=False)
                tr_ld=make_loader(ds_train,args.batch_size,tok.pad_token_id,args.num_workers,
                                  shuffle=True,seed=run['adaptation_seed'])
                dev_ld=make_loader(ds_dev,args.eval_batch_size,tok.pad_token_id,args.num_workers)
                set_seed(run['adaptation_seed'])
                model=build_model(ck,cfg,tok,device)
                # Zero-shot prediction with LoRA inserted but still untrained; sanity for initialization.
                model=attach_lora(model,args)
                if k==ks[0]:
                    init_metrics=evaluate(model,dev_ld,ds_dev,cfg,device)
                    jdump(init_metrics,kd/'pre_adaptation_dev_metrics.json')
                best_epoch,best_dev,trainable=train_one(model,tr_ld,dev_ld,ds_dev,cfg,args,device,kd)
                dev_met=predict_and_eval(model,dev_ld,ds_dev,cfg,device,kd,'final_dev')
                test_met=predict_and_eval(model,test_ld,ds_test,cfg,device,kd,'final_test')
                if diag_required:
                    # Build the exact source-base model for same-essay pre/post representation comparison.
                    ref=build_model(ck,cfg,tok,device)
                    ident={**run,'heldout_prompt':held,'fewshot_k':k,'stage':'lora_adapted'}
                    diagnose(model,ds_test,cfg,args,device,kd/'diagnostics',ident,reference=ref)
                    del ref
                jdump({'run':run,'heldout_prompt':held,'fewshot_k':k,'base_checkpoint':str(bp),
                       'train_file':str(trainpath),'dev_file':str(devpath),'fixed_test_file':str(splitroot/'test.tsv'),
                       'base_arch':ARCH,'representation':'feature_concat_773_bilstm_768_att_pool_log1p_five_masses',
                       'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,
                       'lora_target_modules':args.lora_target_modules,
                       'trainable_params':trainable,'best_epoch':best_epoch,'best_dev_quality':best_dev,
                       'zero_shot_qwk':zero_metrics[b]['qwk'],'test_qwk':test_met['qwk'],
                       'test_rmse':test_met['rmse'],'annotation_policy':cfg.annotation_policy,
                       'regression_weight':cfg.regression_weight,'relevance_weight':cfg.relevance_weight,
                       'polarity_weight':cfg.polarity_weight},kd/'run_config.json')
                logging.info('FINAL prompt=%s run=%02d K=%d QWK %.4f RMSE %.4f',
                             held,run['run_id'],k,test_met['qwk'],test_met['rmse'])
                del model,ds_train,ds_dev,tr_ld,dev_ld
                if device.type=='cuda':torch.cuda.empty_cache()
            del ds_test,test_ld,tok
        rebuild_aggregates(root,args.qwk_results_dirname,shots)
    logging.info('OA-ESR V30 BiLSTM LoRA adaptation and diagnostics complete')


if __name__=='__main__':main()
