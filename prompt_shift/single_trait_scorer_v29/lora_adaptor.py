#!/usr/bin/env python3
"""V29 (V28-style architecture) score-only sentence-SUM baseline: cross-prompt LoRA.

Keep as single_trait_scorer_v29/lora_adaptor.py beside uploaded base_aes.py;
shared ../utils.py must remain available, just as for the base training script.

This is a strict NO-EVIDENCE baseline. No evidence JSON is accessed; there are no
relevance/polarity heads, masses, statistics, labels, or auxiliary losses.

Experiments: 5 base seeds x 5 few-shot split seeds, plus 5 diagonal reruns with a
second optimizer seed = 30 adapted runs at EACH K. All Ks reload fresh base.
Target train/dev/test essay memberships come exclusively from target_splits_v3.
Use dev only to select checkpoints; test labels are used only AFTER selection.
Optional diagnostics: representation shift, score calibration, score-sensitivity
counterfactuals, normalized content geometry, sentence-level vector properties.
"""
import argparse
import copy
import json
import logging
import math
import re
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from base_aes import (ARCH, SPECIALS, AESDataset, OAESR, collate, losses, on_device,
                      evaluate, norm_id, jdump, load_prompt_meta)
from utils import (TRAIT_COLUMNS, set_seed, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   denormalize_score, round_to_step)

EXPECTED_ARCH = 'v28_sentence_transformer_unweighted_sum_layernorm_mse_baseline'
REPRESENTATION = 'layernorm_sum_h_no_evidence'
if ARCH != EXPECTED_ARCH:
    raise RuntimeError(f'Wrong base_aes.py: {ARCH!r} != {EXPECTED_ARCH!r}')


def csv_ints(v):
    out = [int(i.strip()) for i in str(v).split(',') if i.strip()]
    if len(set(out)) != len(out):
        raise ValueError('Repeated values in integer list')
    return out


def parse_args():
    p = argparse.ArgumentParser(description='V29 baseline, NO evidence: 30-run LoRA adaptation and diagnostics')
    for flag in ('data_path', 'prompt_meta_json', 'split_root', 'base_root', 'output_root'):
        p.add_argument('--'+flag, required=True)
    p.add_argument('--heldout_prompts', default='2')
    p.add_argument('--trait', default='organization', choices=list(TRAIT_COLUMNS))
    p.add_argument('--sep', default='\t')
    p.add_argument('--id_col', default='essay_id')
    p.add_argument('--prompt_col', default='essay_set')
    p.add_argument('--text_col', default='essay')
    p.add_argument('--base_seeds', default='12,22,32,42,52')
    p.add_argument('--seeds', default='12,22,32,42,52', help='target split seeds')
    p.add_argument('--seed', type=int, default=1001, help='optimizer seed for first 25 crossed runs')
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
    p.add_argument('--lr', type=float, default=5e-4, help='LoRA adapter LR')
    p.add_argument('--alignment_lr', type=float, default=5e-4, help='sentence/regression module LR')
    p.add_argument('--warmup_ratio', type=float, default=.1)
    p.add_argument('--weight_decay', type=float, default=.01)
    p.add_argument('--max_grad_norm', type=float, default=1.)
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)
    p.add_argument('--lora_dropout', type=float, default=.1)
    p.add_argument('--lora_target_modules', default='query_proj,key_proj,value_proj')
    p.add_argument('--freeze_non_encoder', action='store_true',
                   help='optional LoRA-only ablation; default adapts sentence Transformer and regressor too')
    p.add_argument('--round_step', type=float, default=1.)
    p.add_argument('--run_diagnostics', action='store_true')
    p.add_argument('--diagnostic_shots', default='0,8,64')
    p.add_argument('--diagnostic_max_essays', type=int, default=128, help='0 = all held-out essays')
    p.add_argument('--skip_existing', action='store_true')
    p.add_argument('--save_split_files', action='store_true')
    p.add_argument('--qwk_results_dirname', default='qwk_results_2')
    return p.parse_args()


def read_tsv(path, args):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing experimental split or original TSV: {path}')
    df = pd.read_csv(path, sep=args.sep, low_memory=False)
    for key in (args.id_col, args.prompt_col, args.text_col, args.trait):
        if key not in df.columns:
            raise ValueError(f'{path} missing required field: {key}')
    df[args.prompt_col] = df[args.prompt_col].map(norm_id)
    df[args.trait] = pd.to_numeric(df[args.trait], errors='coerce')
    return df


def validate_split(df, args, held, role, expected_k=None):
    if df.empty: raise ValueError(f'{role}: empty data split')
    if expected_k is not None and len(df) != expected_k:
        raise ValueError(f'{role}: expected {expected_k} essays, found {len(df)}')
    if not (df[args.prompt_col] == held).all():
        raise ValueError(f'{role}: contains essays outside target prompt {held}')
    if df[args.trait].isna().any() or df[args.text_col].isna().any():
        raise ValueError(f'{role}: missing score or essay text')
    if df[args.id_col].map(norm_id).duplicated().any():
        raise ValueError(f'{role}: duplicate essay IDs')


def check_source_matches(df, original_index, args, role):
    """Verify split membership, essay text, prompt and gold trait score against original TSV."""
    for _, row in df.iterrows():
        eid = norm_id(row[args.id_col])
        if eid not in original_index.index:
            raise ValueError(f'{role}: essay {eid} not in original dataset')
        orig = original_index.loc[eid]
        if str(orig[args.text_col]) != str(row[args.text_col]):
            raise ValueError(f'{role}: text mismatch for essay {eid}')
        if norm_id(orig[args.prompt_col]) != norm_id(row[args.prompt_col]):
            raise ValueError(f'{role}: prompt mismatch for essay {eid}')
        if not math.isclose(float(orig[args.trait]), float(row[args.trait]), rel_tol=0, abs_tol=1e-5):
            raise ValueError(f'{role}: Organization score mismatch for essay {eid}')


def check_disjoint(train, dev, test, args):
    sets = [set(d[args.id_col].map(norm_id)) for d in (train, dev, test)]
    for x, y in ((0,1), (0,2), (1,2)):
        overlap = sets[x] & sets[y]
        if overlap:
            raise ValueError(f'Target train/dev/test leakage between {x} and {y}: {sorted(overlap)[:8]}')


def make_schedule(base_seeds, split_seeds, seed, repeated_seed):
    if (len(base_seeds) != 5 or len(split_seeds) != 5 or
            set(base_seeds) != set(split_seeds) or seed == repeated_seed):
        raise ValueError('30-run protocol requires 5 matching unique base/split seeds and distinct optimizer seeds')
    rows=[]
    for b in base_seeds:
        for split in sorted(split_seeds):
            rows.append(dict(base_seed=b, split_seed=split, adaptation_seed=seed,
                             phase='crossed_5x5', is_repeat=False))
    for b in base_seeds:
        rows.append(dict(base_seed=b, split_seed=b, adaptation_seed=repeated_seed,
                         phase='diagonal_repeat', is_repeat=True))
    for index, row in enumerate(rows, 1):
        row['run_id'] = index
        row['run_name'] = (f'run_{index:02d}_B{row["base_seed"]}_S{row["split_seed"]}'
                           f'_A{row["adaptation_seed"]}')
    return rows


def load_checkpoint(path, args, held, base_seed):
    file = Path(path)/'best_model.pt'
    if not file.exists(): raise FileNotFoundError(f'Base checkpoint missing: {file}')
    checkpoint = torch.load(file, map_location='cpu', weights_only=False)
    if checkpoint.get('arch') != EXPECTED_ARCH:
        raise ValueError(f'Incorrect baseline architecture in {file}: {checkpoint.get("arch")}')
    if checkpoint.get('representation') != REPRESENTATION or checkpoint.get('loss_type') != 'mse_only':
        raise ValueError(f'{file} is not an MSE-only sentence-SUM baseline checkpoint')
    state=checkpoint.get('model_state_dict',{})
    if any('relevance_head' in name or 'polarity_head' in name or 'polarity_projections' in name for name in state):
        raise ValueError('Unexpected evidence-head parameters in baseline model checkpoint')
    cfg=checkpoint.get('args')
    if not isinstance(cfg,dict):raise ValueError(f'Missing training args in {file}')
    if norm_id(cfg.get('heldout_prompt')) != held or cfg.get('trait') != args.trait:
        raise ValueError(f'Checkpoint trait/heldout prompt mismatch: {file}')
    if checkpoint.get('seed') != base_seed:
        if args.strict_seed_match:raise ValueError(f'Checkpoint seed mismatch: {file}')
        logging.warning('Base checkpoint reported seed %s; expected %s',checkpoint.get('seed'),base_seed)
    return checkpoint


def config_for_checkpoint(ck, args):
    cfg = argparse.Namespace(**copy.deepcopy(ck['args']))
    cfg.round_step = args.round_step
    # Use exact base model input schema, do not override tokenizer/sentence architecture.
    for key in ('id_col','prompt_col','text_col','trait'):
        if getattr(cfg,key) != getattr(args,key):
            raise ValueError(f'Adaptation split schema {key} differs from base training checkpoint')
    return cfg


def load_model(ck, cfg, tokenizer, device):
    model = DiagnosticBaseline(cfg, len(tokenizer))
    model.load_state_dict(ck['model_state_dict'],strict=True)
    return model.to(device)


def apply_lora(model, args):
    from peft import LoraConfig, TaskType, get_peft_model
    targets=[x.strip() for x in args.lora_target_modules.split(',') if x.strip()]
    if not targets:raise ValueError('LoRA targets must be nonempty')
    modules={name.rsplit('.',1)[-1] for name, module in model.encoder.named_modules()
             if isinstance(module,nn.Linear)}
    missing=set(targets)-modules
    if missing:
        raise ValueError(f'LoRA target modules not in DeBERTa: {sorted(missing)}; present: {sorted(modules)[:35]}')
    peft_cfg=LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
                        r=args.lora_r, lora_alpha=args.lora_alpha,
                        lora_dropout=args.lora_dropout, target_modules=targets,bias='none')
    model.encoder=get_peft_model(model.encoder,peft_cfg)
    for p in model.parameters():p.requires_grad=False
    for name, p in model.encoder.named_parameters():
        if 'lora_' in name:p.requires_grad=True
    if not args.freeze_non_encoder:
        for key in ('sentence_position','sentence_attention','evidence_norm','regression_head'):
            for param in getattr(model,key).parameters():param.requires_grad=True
    if not any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError('PEFT created no trainable encoder adapters')
    if any(p.requires_grad for n,p in model.encoder.named_parameters() if 'lora_' not in n):
        raise RuntimeError('Non-LoRA encoder weights unexpectedly trainable')
    return model


def count_parameters(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                lora=sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and 'lora_' in n))


def get_loader(ds, batch_size, pad_id, workers, shuffled=False, seed=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffled,
                      generator=torch.Generator().manual_seed(seed) if shuffled else None,
                      num_workers=workers,collate_fn=partial(collate,pad_id=pad_id),
                      pin_memory=torch.cuda.is_available())


def optimized_groups(model, args):
    adapters=[];others=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('encoder.'):
            if 'lora_' not in name:raise RuntimeError(f'Unexpected unfrozen encoder parameter: {name}')
            adapters.append(p)
        else:others.append(p)
    if not adapters:raise RuntimeError('No LoRA parameters for optimizer')
    groups=[{'params':adapters,'lr':args.lr}]
    if others:groups.append({'params':others,'lr':args.alignment_lr})
    return groups


def train_adaptation(model, train_loader, dev_loader, dev_ds, cfg, args, device, directory):
    optimizer=torch.optim.AdamW(optimized_groups(model,args),weight_decay=args.weight_decay)
    total_steps=max(1,math.ceil(len(train_loader)/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(total_steps*args.warmup_ratio),total_steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    saved_names={n for n,p in model.named_parameters() if p.requires_grad}
    best_epoch=0;best_quality=-float('inf');patience=0;history=[]
    ck_file=directory/'best_lora_trainable.pt'
    for epoch in range(1,args.num_epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        epoch_losses=[]
        for step,cpu in enumerate(tqdm(train_loader,desc=f'V29 LoRA epoch {epoch}',leave=False),1):
            batch=on_device(cpu,device)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                output=model(batch['input_ids'],batch['attention_mask'],
                             batch['sentence_positions'],batch['sentence_mask'])
                loss,_=losses(output,batch,cfg)
            start=((step-1)//args.grad_accum_steps)*args.grad_accum_steps
            group_size=min(args.grad_accum_steps,len(train_loader)-start)
            scaler.scale(loss/group_size).backward()
            epoch_losses.append(float(loss.detach()))
            if step%args.grad_accum_steps==0 or step==len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        dev_metrics=evaluate(model,dev_loader,dev_ds,cfg,device)
        value=dev_metrics['qwk']
        quality=float(value) if value is not None and math.isfinite(float(value)) else -dev_metrics['losses']['score']
        history.append({'epoch':epoch,'train_mse':float(np.mean(epoch_losses)),
                        'dev':dev_metrics,'selection_quality':quality})
        jdump(history,directory/'training_history.json')
        logging.info('Epoch %d dev QWK %.4f RMSE %.4f, train MSE %.5f',
                     epoch,dev_metrics['qwk'],dev_metrics['rmse'],np.mean(epoch_losses))
        if best_epoch==0 or quality>best_quality:
            best_epoch=epoch;best_quality=quality;patience=0
            state=model.state_dict()
            selected={name:state[name].detach().cpu().clone() for name in saved_names}
            if set(selected)!=saved_names:raise RuntimeError('Trainable state keys were not found')
            torch.save({'trainable_state_dict':selected,'arch':ARCH,'base_required':True,
                        'best_epoch':best_epoch,'best_dev_quality':best_quality,
                        'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,
                        'lora_dropout':args.lora_dropout,
                        'lora_target_modules':args.lora_target_modules},ck_file)
        else:
            patience+=1
        if patience>=args.patience:break
    restored=torch.load(ck_file,map_location='cpu',weights_only=False)['trainable_state_dict']
    current=model.state_dict()
    if set(restored)-set(current):raise ValueError('Bad trainable checkpoint keys')
    model.load_state_dict(restored,strict=False)
    for name,value in restored.items():
        if not torch.equal(model.state_dict()[name].detach().cpu(),value):
            raise RuntimeError(f'Checkpoint restoration failed for {name}')
    return {'best_epoch':best_epoch,'best_dev_quality':best_quality,
            'epochs_executed':len(history),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}


def evaluate_and_write(model,loader,ds,cfg,device,path,prefix):
    metrics=evaluate(model,loader,ds,cfg,device,save_predictions=path/f'{prefix}_predictions.csv')
    jdump(metrics,path/f'{prefix}_metrics.json')
    return metrics


class DiagnosticBaseline(OAESR):
    """Exact baseline scoring, plus optional inspectable encoder/sentence outputs."""
    def forward(self,input_ids,attention_mask,sentence_positions,sentence_mask,
                return_details=False):
        b,nw,_=input_ids.shape
        dim=self.encoder.config.hidden_size
        sentence=torch.zeros((b,sentence_mask.shape[1],dim),dtype=torch.float32,device=input_ids.device)
        for w in range(nw):
            active=attention_mask[:,w,:].any(dim=-1)
            if not bool(active.any()):continue
            idx=active.nonzero(as_tuple=True)[0]
            output=self.encoder(input_ids=input_ids[idx,w,:],
                                attention_mask=attention_mask[idx,w,:]).last_hidden_state
            loc=sentence_positions[idx,w,:]
            found=loc>=0
            if not bool(found.any()):continue
            row,col=found.nonzero(as_tuple=True)
            sentence=sentence.index_put((idx[row],col),output[row,loc[row,col]].float(),accumulate=False)
        n=sentence.shape[1]
        if n>self.sentence_position.num_embeddings:raise ValueError('Sentence count exceeds checkpoint capacity')
        contextual=sentence+self.sentence_position(torch.arange(n,device=input_ids.device)).unsqueeze(0)
        contextual=self.sentence_attention(contextual,src_key_padding_mask=~sentence_mask)
        pooled=(contextual.float()*sentence_mask.unsqueeze(-1).float()).sum(dim=1)
        representation=self.evidence_norm(pooled)
        pred=torch.sigmoid(self.regression_head(representation).float())
        result={'preds':pred,'pooled_content':pooled,'regression_input':representation}
        if return_details:
            result.update(sentence_pre=sentence,contextual_sentence=contextual)
        return result

    def score_from_context(self,contextual,mask,variation='normal'):
        """Post-contextualization perturbations, holding representations fixed."""
        n=mask.long().sum(dim=-1).clamp_min(1)
        weight=mask.float()
        if variation=='first_only':
            weight=torch.zeros_like(weight);weight[:,0]=mask[:,0].float()
        elif variation=='last_only':
            weight=torch.zeros_like(weight)
            weight.scatter_(1,(n-1).unsqueeze(1),1.)
        elif variation=='drop_first':weight[:,0]=0
        elif variation=='drop_last':weight.scatter_(1,(n-1).unsqueeze(1),0.)
        elif variation=='drop_high_norm':
            norms=contextual.float().norm(dim=-1).masked_fill(~mask,float('-inf'))
            weight.scatter_(1,norms.argmax(dim=1,keepdim=True),0.)
        elif variation=='drop_low_norm':
            norms=contextual.float().norm(dim=-1).masked_fill(~mask,float('inf'))
            weight.scatter_(1,norms.argmin(dim=1,keepdim=True),0.)
        elif variation=='zero_content':
            weight=torch.zeros_like(weight)
        elif variation!='normal':raise ValueError(f'Unknown diagnostic intervention: {variation}')
        pooled=(contextual.float()*weight.unsqueeze(-1)).sum(dim=1)
        v=self.evidence_norm(pooled)
        if variation=='zero_content':v=torch.zeros_like(v)
        return torch.sigmoid(self.regression_head(v).float())


def safe_cos(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x.dot(y)/norm) if norm>1e-12 else float('nan')


def safe_corr(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
    if len(x)<3 or min(float(np.std(x)),float(np.std(y)))<1e-10:return float('nan')
    return float(np.corrcoef(x,y)[0,1])


def qwk_and_errors(gold,pred):
    gold=np.asarray(gold,dtype=float);pred=np.asarray(pred,dtype=float)
    if not len(gold):return {'n':0}
    return {'n':len(gold),
            'qwk':float(cohen_kappa_score(gold,pred,weights='quadratic')) if len(set(gold))>1 else float('nan'),
            'rmse':float(np.sqrt(np.mean((pred-gold)**2))),
            'mae':float(np.mean(abs(pred-gold))),
            'bias':float(np.mean(pred-gold)),
            'exact_accuracy':float(np.mean(abs(pred-gold)<1e-6)),
            'within_one_accuracy':float(np.mean(abs(pred-gold)<=1.000001))}


def subset_for_diagnostics(ds,count):
    if count<=0 or count>=len(ds):return ds
    indices=np.sort(np.random.RandomState(42771).choice(len(ds),size=count,replace=False))
    result=copy.copy(ds)
    result.items=[copy.copy(ds.items[int(i)]) for i in indices]
    result.df=ds.df.iloc[indices].reset_index(drop=True)
    return result


def diagnose(model,ds,cfg,args,device,folder,info,reference=None):
    """Run fixed held-out diagnostics AFTER checkpoint selection (no training)."""
    folder.mkdir(parents=True,exist_ok=True)
    selected=subset_for_diagnostics(ds,args.diagnostic_max_essays)
    loader=get_loader(selected,1,selected.tok.pad_token_id,0)
    model.eval()
    if reference is not None:reference.eval()
    variants=('normal','first_only','last_only','drop_first','drop_last',
              'drop_high_norm','drop_low_norm','zero_content')
    essay_rows=[];sent_rows=[];shift_rows=[];counterfactuals=[];centroid_vectors=defaultdict(list)
    with torch.no_grad():
        for cpu in tqdm(loader,desc='V29 representation diagnostics',leave=False):
            batch=on_device(cpu,device)
            index=cpu['idx'][0]
            it=selected.items[index]
            inputs=[batch[k] for k in ('input_ids','attention_mask','sentence_positions','sentence_mask')]
            out=model(*inputs,return_details=True)
            mask=batch['sentence_mask'][0].cpu().numpy().astype(bool)
            before=out['sentence_pre'][0].detach().cpu().numpy()[mask]
            after=out['contextual_sentence'][0].detach().cpu().numpy()[mask]
            pooled=out['pooled_content'][0].detach().cpu().numpy()
            rep=out['regression_input'][0].detach().cpu().numpy()
            prediction=float(out['preds'][0,0]);lo,hi=it['range']
            raw=float(denormalize_score(prediction,lo,hi))
            rounded=float(np.clip(round_to_step(raw,args.round_step),lo,hi))
            centroid_vectors[float(it['gold'])].append(rep)
            ess={'essay_id':it['essay_id'],'gold_score':it['gold'],'prediction':rounded,
                 'raw_prediction':raw,'num_sentences':len(before),
                 'pooled_norm':float(np.linalg.norm(pooled)),
                 'normalized_norm':float(np.linalg.norm(rep)),
                 'mean_pre_norm':float(np.linalg.norm(before,axis=-1).mean()),
                 'mean_context_norm':float(np.linalg.norm(after,axis=-1).mean()),
                 'mean_pre_post_cosine':float(np.nanmean([safe_cos(a,b) for a,b in zip(before,after)]))}
            essay_rows.append({**info,**ess})
            for j,(x,y) in enumerate(zip(before,after)):
                sent_rows.append({**info,'essay_id':it['essay_id'],'sentence_id':j,
                                  'gold_score':it['gold'],'pre_norm':float(np.linalg.norm(x)),
                                  'context_norm':float(np.linalg.norm(y)),
                                  'pre_context_cosine':safe_cos(x,y),
                                  'context_fraction_of_sum_norm':float(np.linalg.norm(y)/(np.linalg.norm(pooled)+1e-9))})
            for mode in variants:
                p=prediction if mode=='normal' else float(model.score_from_context(
                    out['contextual_sentence'],batch['sentence_mask'],mode)[0,0])
                raw2=float(denormalize_score(p,lo,hi))
                round2=float(np.clip(round_to_step(raw2,args.round_step),lo,hi))
                counterfactuals.append({**info,'essay_id':it['essay_id'],'gold_score':it['gold'],
                                        'condition':mode,'raw_prediction':raw2,'prediction':round2,
                                        'raw_change_from_normal':raw2-raw})
            if reference is not None:
                ref=reference(*inputs,return_details=True)
                rpre=ref['sentence_pre'][0].detach().cpu().numpy()[mask]
                rafter=ref['contextual_sentence'][0].detach().cpu().numpy()[mask]
                shift_rows.append({**info,'essay_id':it['essay_id'],
                    'encoder_sentence_cosine':float(np.nanmean([safe_cos(x,y) for x,y in zip(before,rpre)])),
                    'contextual_sentence_cosine':float(np.nanmean([safe_cos(x,y) for x,y in zip(after,rafter)])),
                    'pooled_sum_cosine':safe_cos(pooled,ref['pooled_content'][0].detach().cpu().numpy()),
                    'regression_input_cosine':safe_cos(rep,ref['regression_input'][0].detach().cpu().numpy()),
                    'normalized_prediction_change':float(prediction-ref['preds'][0,0])})
    essays=pd.DataFrame(essay_rows)
    samples=pd.DataFrame(sent_rows)
    interventions=pd.DataFrame(counterfactuals)
    essays.to_csv(folder/'essay_representation_geometry.csv',index=False)
    samples.to_csv(folder/'sentence_representation_geometry.csv',index=False)
    pd.DataFrame(shift_rows,columns=list(info)+['essay_id','encoder_sentence_cosine',
            'contextual_sentence_cosine','pooled_sum_cosine','regression_input_cosine',
            'normalized_prediction_change']).to_csv(folder/'base_vs_adapt_representation_shift.csv',index=False)
    interventions.to_csv(folder/'prediction_interventions_essay.csv',index=False)
    per_cond=[]
    normal=interventions[interventions.condition=='normal'].set_index('essay_id')
    for condition,grp in interventions.groupby('condition'):
        values=qwk_and_errors(grp['gold_score'],grp['prediction'])
        candidate=grp.set_index('essay_id').loc[normal.index]
        deltas=(candidate['raw_prediction']-normal['raw_prediction']).to_numpy()
        per_cond.append({**info,'condition':condition,**values,
                         'mean_abs_raw_score_change':float(np.mean(abs(deltas))),
                         'fraction_rounded_changed':float(np.mean(candidate['prediction'].to_numpy()!=normal['prediction'].to_numpy()))})
    pd.DataFrame(per_cond).to_csv(folder/'prediction_interventions.csv',index=False)
    centroid_rows=[]
    centroids={gold:np.mean(vectors,axis=0) for gold,vectors in centroid_vectors.items()}
    for x in sorted(centroids):
        for y in sorted(centroids):
            if y<=x:continue
            centroid_rows.append({**info,'gold_a':x,'gold_b':y,'gold_gap':y-x,
                                  'cosine':safe_cos(centroids[x],centroids[y]),
                                  'euclidean_distance':float(np.linalg.norm(centroids[x]-centroids[y])),
                                  'count_a':len(centroid_vectors[x]),'count_b':len(centroid_vectors[y])})
    pd.DataFrame(centroid_rows).to_csv(folder/'regression_input_gold_centroids.csv',index=False)
    calibration=essays.groupby('gold_score').agg(n=('essay_id','size'),
                       mean_prediction=('prediction','mean'),mean_raw_prediction=('raw_prediction','mean'),
                       mean_sentence_count=('num_sentences','mean')).reset_index()
    calibration['bias']=calibration['mean_raw_prediction']-calibration['gold_score']
    for key,val in info.items():calibration[key]=val
    calibration.to_csv(folder/'calibration_by_gold.csv',index=False)
    summary={**info,'n_diagnostic_essays':len(essays),
             'sentence_count_gold_correlation':safe_corr(essays.gold_score,essays.num_sentences),
             'pooled_norm_gold_correlation':safe_corr(essays.gold_score,essays.pooled_norm),
             'average_pre_post_context_cosine':float(essays.mean_pre_post_cosine.mean()),
             'mean_abs_change_if_only_first_sentence':next(x['mean_abs_raw_score_change'] for x in per_cond if x['condition']=='first_only'),
             'mean_abs_change_if_only_last_sentence':next(x['mean_abs_raw_score_change'] for x in per_cond if x['condition']=='last_only'),
             'mean_abs_change_if_zero_content':next(x['mean_abs_raw_score_change'] for x in per_cond if x['condition']=='zero_content'),
             'note':'Inference-only counterfactuals hold contextual sentence vectors fixed; not causal evidence faithfulness.'}
    if shift_rows:
        for field in ('encoder_sentence_cosine','contextual_sentence_cosine','pooled_sum_cosine','regression_input_cosine'):
            summary['mean_'+field]=float(pd.DataFrame(shift_rows)[field].mean())
    jdump(summary,folder/'diagnostic_summary.json')
    return summary


def aggregate_results(root,results_dirname):
    root=Path(root)
    aggregate=root/'diagnostics_aggregate';aggregate.mkdir(parents=True,exist_ok=True)
    names=('essay_representation_geometry','sentence_representation_geometry',
           'base_vs_adapt_representation_shift','prediction_interventions',
           'regression_input_gold_centroids','calibration_by_gold')
    for name in names:
        paths=sorted(root.glob(f'heldout_*/**/diagnostics/{name}.csv'))
        frames=[]
        for file in paths:
            try:
                data=pd.read_csv(file)
                if len(data):frames.append(data)
            except (OSError,pd.errors.EmptyDataError):pass
        if not frames:continue
        df=pd.concat(frames,ignore_index=True)
        df.to_csv(aggregate/f'{name}_all_runs.csv',index=False)
        keys=[k for k in ('heldout_prompt','fewshot_k','condition','gold_score','gold_gap') if k in df]
        exclude={'essay_id','run_id','base_seed','split_seed','adaptation_seed','sentence_id',
                 'prediction','raw_prediction','gold_a','gold_b','gold_score','fewshot_k'}
        numerical=[k for k in df.select_dtypes(include=[np.number]).columns if k not in exclude and k not in keys]
        if keys and numerical:
            by=df.groupby(keys,dropna=False)[numerical].agg(['mean','std','count']).reset_index()
            by.columns=['_'.join(str(c) for c in col if c) if isinstance(col,tuple) else col for col in by.columns]
            by.to_csv(aggregate/f'{name}_aggregate.csv',index=False)
    summaries=[]
    for file in sorted(root.glob('heldout_*/**/diagnostics/diagnostic_summary.json')):
        try:summaries.append(json.loads(file.read_text()))
        except (OSError,ValueError):continue
    if summaries:
        df=pd.DataFrame(summaries)
        df.to_csv(aggregate/'diagnostic_summaries_all_runs.csv',index=False)
        numeric=[k for k in df.select_dtypes(include=[np.number]) if k not in ('fewshot_k','base_seed','split_seed','adaptation_seed','run_id')]
        if numeric:
            ag=df.groupby(['heldout_prompt','fewshot_k'],dropna=False)[numeric].agg(['mean','std','count']).reset_index()
            ag.columns=['_'.join(str(c) for c in col if c) if isinstance(col,tuple) else col for col in ag.columns]
            ag.to_csv(aggregate/'diagnostic_summaries_aggregate.csv',index=False)
    rows=[]
    # K=0: five actual base seeds, not inflated to 30 artificially repeated test metrics.
    for file in sorted(root.glob('heldout_*/zero_base_seed_*/zero_shot_test_metrics.json')):
        held=re.search(r'heldout_(\d+)',str(file));base=re.search(r'zero_base_seed_(\d+)',str(file))
        if not (held and base):continue
        m=json.loads(file.read_text())
        rows.append({'heldout_prompt':held.group(1),'fewshot_k':0,'base_seed':int(base.group(1)),
                     'qwk':m['qwk'],'rmse':m['rmse'],'n':m['n']})
    for file in sorted(root.glob('heldout_*/run_*/k_*/final_test_metrics.json')):
        held=re.search(r'heldout_(\d+)',str(file));k=re.search(r'/k_(\d+)',str(file))
        run=re.search(r'run_(\d+)_B(\d+)_S(\d+)_A(\d+)',str(file))
        if not (held and k and run):continue
        m=json.loads(file.read_text())
        rows.append({'heldout_prompt':held.group(1),'fewshot_k':int(k.group(1)),
                     'run_id':int(run.group(1)),'base_seed':int(run.group(2)),
                     'split_seed':int(run.group(3)),'adaptation_seed':int(run.group(4)),
                     'qwk':m['qwk'],'rmse':m['rmse'],'n':m['n']})
    if rows:
        qdir=root/results_dirname;qdir.mkdir(exist_ok=True)
        all_runs=pd.DataFrame(rows);all_runs.to_csv(qdir/'all_test_metrics_by_repeat.csv',index=False)
        summary=all_runs.groupby(['heldout_prompt','fewshot_k'])[['qwk','rmse']].agg(['mean','std','count']).reset_index()
        summary.columns=['_'.join(str(c) for c in col if c) if isinstance(col,tuple) else col for col in summary.columns]
        summary.to_csv(qdir/'test_metrics_aggregate.csv',index=False)
    jdump({'architecture':ARCH,'annotation_files_used':False,
           'notes':['K=0 contains 5 independent base checkpoints, not 30 repeated records.',
                    'Each K reloads base weights and trains LoRA from scratch.',
                    'All diagnostics use fixed target test subset for analysis only.',
                    'Interventions on contextual vectors are not causal sentence importance.']},aggregate/'README.json')


def main():
    args=parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if (min(args.batch_size,args.eval_batch_size,args.grad_accum_steps,args.num_epochs,
            args.patience,args.lora_r,args.lora_alpha)<1 or args.num_workers<0 or
            not 0<=args.lora_dropout<1 or args.diagnostic_max_essays<0 or args.round_step<=0):
        raise ValueError('Invalid training/LoRA/diagnostic configuration')
    bases=csv_ints(args.base_seeds);seeds=csv_ints(args.seeds)
    ks=sorted(csv_ints(args.fewshot_sizes))
    if not ks or ks[0]<=0:raise ValueError('K sizes must be positive')
    probe_ks=set(csv_ints(args.diagnostic_shots))
    if not probe_ks.issubset(set(ks)|{0}):raise ValueError('Diagnostic K must be 0 or among few-shot sizes')
    schedule=make_schedule(bases,seeds,args.seed,args.repeat_adaptation_seed)
    original=read_tsv(args.data_path,args)
    original=original[original[args.trait].notna() & original[args.text_col].notna()].reset_index(drop=True)
    if original[args.id_col].map(norm_id).duplicated().any():
        raise ValueError('Duplicate essay IDs in original data')
    original_index=original.set_index(original[args.id_col].map(norm_id),drop=False)
    meta=load_prompt_meta(args.prompt_meta_json)
    prompt_map={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(original,[args.trait])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root=Path(args.output_root);root.mkdir(parents=True,exist_ok=True)
    for held in [norm_id(v) for v in args.heldout_prompts.split(',') if v.strip()]:
        base_paths={};base_cps={}
        for b in bases:
            path=Path(args.base_root)/args.base_checkpoint_template.format(heldout_prompt=held,seed=b)
            base_paths[b]=path;base_cps[b]=load_checkpoint(path,args,held,b)
        first_cfg=config_for_checkpoint(base_cps[bases[0]],args)
        config_fields=('max_length','max_windows','max_sentence_positions','sentence_heads',
                       'sentence_layers','sentence_ffn','essay_model_name','trait_description','dropout')
        for b in bases[1:]:
            current=config_for_checkpoint(base_cps[b],args)
            for field in config_fields:
                if getattr(current,field)!=getattr(first_cfg,field):
                    raise ValueError(f'Base seed {b} inconsistent input/model configuration {field}')
        held_root=root/f'heldout_{held}';held_root.mkdir(exist_ok=True)
        pd.DataFrame(schedule).to_csv(held_root/'run_schedule_30.csv',index=False)
        splitroot=Path(args.split_root)/f'heldout_{held}'
        test_df=read_tsv(splitroot/'test.tsv',args)
        validate_split(test_df,args,held,'fixed target test')
        check_source_matches(test_df,original_index,args,'fixed target test')
        zero_metrics={}
        for run in schedule:
            b=run['base_seed'];seed=run['split_seed'];ck=base_cps[b]
            cfg=config_for_checkpoint(ck,args)
            tokenizer=AutoTokenizer.from_pretrained(str(base_paths[b]),use_fast=True)
            ids=[tokenizer.convert_tokens_to_ids(key) for key in SPECIALS]
            if any(i is None or i==tokenizer.unk_token_id for i in ids) or len(set(ids))!=len(SPECIALS):
                raise ValueError(f'Checkpoint missing [PROMPT]/[TRAIT]/[ESSAY]/[SPAN]: {base_paths[b]}')
            warnings=[]
            ds_test=AESDataset(test_df,tokenizer,cfg,meta,prompt_map,ranges,fallback,warnings)
            ds_test.tok=tokenizer  # V29 base dataset doesn't store tokenizer; diagnostics require pad ID
            ld_test=get_loader(ds_test,args.eval_batch_size,tokenizer.pad_token_id,args.num_workers)
            run_path=held_root/run['run_name'];run_path.mkdir(exist_ok=True)
            if b not in zero_metrics:
                zero_path=held_root/f'zero_base_seed_{b}';zero_path.mkdir(exist_ok=True)
                set_seed(b)
                zero=load_model(ck,cfg,tokenizer,device)
                zero_metrics[b]=evaluate_and_write(zero,ld_test,ds_test,cfg,device,zero_path,'zero_shot_test')
                if args.run_diagnostics and 0 in probe_ks:
                    ident={'heldout_prompt':held,'fewshot_k':0,'base_seed':b,'split_seed':b,
                           'adaptation_seed':0,'run_id':0,'stage':'zero_shot'}
                    diagnose(zero,ds_test,cfg,args,device,zero_path/'diagnostics',ident)
                del zero
                if device.type=='cuda':torch.cuda.empty_cache()
            jdump(zero_metrics[b],run_path/'zero_shot_test_metrics.json')
            for k in ks:
                destination=run_path/f'k_{k}';destination.mkdir(exist_ok=True)
                required=['training_history.json','best_lora_trainable.pt','final_dev_metrics.json',
                          'final_test_metrics.json','final_test_predictions.csv','run_config.json']
                if args.run_diagnostics and k in probe_ks:
                    required.extend([f'diagnostics/{name}.csv' for name in (
                        'essay_representation_geometry','sentence_representation_geometry',
                        'prediction_interventions','base_vs_adapt_representation_shift',
                        'calibration_by_gold','regression_input_gold_centroids')])
                    required.append('diagnostics/diagnostic_summary.json')
                if args.skip_existing and all((destination/x).is_file() for x in required):
                    logging.info('Skipping completed %s',destination)
                    continue
                train_file=splitroot/f'seed_{seed}'/f'fewshot_{k}.tsv'
                dev_file=splitroot/f'seed_{seed}'/args.dev_file_template.format(k=k)
                train=read_tsv(train_file,args);dev=read_tsv(dev_file,args)
                validate_split(train,args,held,f'fewshot K={k}',expected_k=k)
                validate_split(dev,args,held,f'dev K={k}')
                check_disjoint(train,dev,test_df,args)
                check_source_matches(train,original_index,args,f'train K={k}')
                check_source_matches(dev,original_index,args,f'dev K={k}')
                train_ds=AESDataset(train,tokenizer,cfg,meta,prompt_map,ranges,fallback,warnings)
                dev_ds=AESDataset(dev,tokenizer,cfg,meta,prompt_map,ranges,fallback,warnings)
                jdump({'heldout_prompt':held,'fewshot_k':k,'base_seed':b,'split_seed':seed,
                       'train_essays':len(train),'dev_essays':len(dev),'fixed_test_essays':len(test_df),
                       'train_source':str(train_file),'dev_source':str(dev_file),
                       'test_source':str(splitroot/'test.tsv'),
                       'annotation_files_used':False,'loss':'MSE_only'},destination/'dataset_summary.json')
                pd.DataFrame(warnings,columns=['essay_id','type','detail']).to_csv(destination/'encoding_warnings.csv',index=False)
                if args.save_split_files:
                    split_out=destination/'splits';split_out.mkdir(exist_ok=True)
                    train.to_csv(split_out/'fewshot_train.tsv',sep=args.sep,index=False)
                    dev.to_csv(split_out/'fewshot_dev.tsv',sep=args.sep,index=False)
                train_ld=get_loader(train_ds,args.batch_size,tokenizer.pad_token_id,
                                    args.num_workers,shuffled=True,seed=run['adaptation_seed'])
                dev_ld=get_loader(dev_ds,args.eval_batch_size,tokenizer.pad_token_id,args.num_workers)
                set_seed(run['adaptation_seed'])
                model=load_model(ck,cfg,tokenizer,device)
                model=apply_lora(model,args)
                param_counts=count_parameters(model)
                if k==ks[0]:
                    jdump(evaluate(model,dev_ld,dev_ds,cfg,device),destination/'pre_adaptation_dev_metrics.json')
                details=train_adaptation(model,train_ld,dev_ld,dev_ds,cfg,args,device,destination)
                dm=evaluate_and_write(model,dev_ld,dev_ds,cfg,device,destination,'final_dev')
                tm=evaluate_and_write(model,ld_test,ds_test,cfg,device,destination,'final_test')
                if args.run_diagnostics and k in probe_ks:
                    ref=load_model(ck,cfg,tokenizer,device)
                    ident={**run,'heldout_prompt':held,'fewshot_k':k,'stage':'adapted'}
                    diagnose(model,ds_test,cfg,args,device,destination/'diagnostics',ident,reference=ref)
                    del ref
                jdump({'run':run,'heldout_prompt':held,'fewshot_k':k,
                       'base_checkpoint':str(base_paths[b]),'architecture':ARCH,
                       'representation':REPRESENTATION,'loss':'MSE_only',
                       'annotations_used':False,'lora_r':args.lora_r,'lora_alpha':args.lora_alpha,
                       'lora_dropout':args.lora_dropout,'lora_target_modules':args.lora_target_modules,
                       'freeze_non_encoder':args.freeze_non_encoder,
                       'parameter_counts':param_counts,'training_summary':details,
                       'base_zero_shot_qwk':zero_metrics[b]['qwk'],
                       'test_qwk':tm['qwk'],'test_rmse':tm['rmse']},destination/'run_config.json')
                logging.info('FINISHED held=%s run=%02d K=%d QWK=%.4f RMSE=%.4f',
                             held,run['run_id'],k,tm['qwk'],tm['rmse'])
                del model,train_ds,dev_ds,train_ld,dev_ld
                if device.type=='cuda':torch.cuda.empty_cache()
            del ds_test,ld_test,tokenizer
        aggregate_results(root,args.qwk_results_dirname)
    logging.info('V29 baseline LoRA adaptation finished')


if __name__=='__main__':
    main()
