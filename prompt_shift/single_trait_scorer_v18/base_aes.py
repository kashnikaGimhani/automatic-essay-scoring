#!/usr/bin/env python3
"""V18: Joint self-attention + rubric-conditioned GOLD prototype anchors.

Single shared DeBERTa encodes [prompt + essay, score-level rubric] per candidate.
The source-TRAIN-ONLY anchor bank contains weighted GOLD-CONDITIONED joint-pair
representations. No target/dev gold labels are used in the bank. Inference uses
all candidate rubrics; labels only enter anchor refresh and training losses.

Rubric level keys are preserved. Candidate values are mapped separately onto
resolved dataset scales (P7 Organization: 0..3 -> 0,2,4,6; P8: 1..6 -> 2..12).
Intermediate dataset scores use two-adjacent-rubric soft targets.
"""
import argparse, copy, json, math, os, shutil, sys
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import (TRAIT_COLUMNS, set_seed, ensure_dir, save_json, load_json,
                   normalize_prompt_id, build_prompt_text_map,
                   build_score_ranges_from_hardcoded, build_global_trait_fallback,
                   split_source_by_prompt, format_metrics_for_print,
                   get_range_for_trait as original_get_range_for_trait,
                   normalize_score, denormalize_score, round_to_step)

ARCH = 'joint_self_attention_gold_conditioned_ordinal_prototypes_v18'

def get_range_for_trait(ranges,pid,trait,fallback):
    pid=normalize_prompt_id(pid)
    if trait=='organization' and pid=='7': return {'min':0.,'max':6.}
    if trait=='organization' and pid=='8': return {'min':2.,'max':12.}
    return original_get_range_for_trait(ranges,pid,trait,fallback)

def rubric_items(meta,pid,trait,field):
    info=meta.get(pid,{})
    vals=info.get(field,{})
    vals=vals.get(trait,{}) if isinstance(vals,dict) else {}
    if not vals:
        for key in ('cross_attention_score_texts','trait_score_level_directions'):
            candidate=info.get(key,{})
            vals=candidate.get(trait,{}) if isinstance(candidate,dict) else {}
            if vals:break
    result=[]
    for k,v in (vals.items() if isinstance(vals,dict) else []):
        try: score=float(k)
        except (ValueError,TypeError):continue
        if str(v).strip():result.append((score,str(v).strip()))
    return sorted(result)

def soft_interpolation(g,positions):
    """Positions must be increasing in normalized space; exact matches are one hot."""
    result=np.zeros(len(positions),dtype=np.float32)
    if len(positions)==1:result[0]=1.;return result
    if g < positions[0]-1e-5 or g > positions[-1]+1e-5:
        raise ValueError(f'Normalized gold {g} outside candidate positions {positions}')
    if g<=positions[0]:result[0]=1.;return result
    if g>=positions[-1]:result[-1]=1.;return result
    hi=int(np.searchsorted(positions,g,side='left'))
    lo=hi-1
    if abs(g-positions[hi])<1e-6:result[hi]=1.;return result
    factor=(g-positions[lo])/(positions[hi]-positions[lo])
    result[lo]=1-factor;result[hi]=factor
    return result

class PrototypeAESDataset(Dataset):
    """Pre-tokenize individual essay and rubric segments; construct pairs on demand."""
    def __init__(self,df,tokenizer,trait,prompt_meta,prompt_text_map,ranges,fallback,args):
        self.df=df.reset_index(drop=True).copy()
        self.trait=trait;self.tokenizer=tokenizer
        self.prompt_ids=[normalize_prompt_id(v) for v in self.df[args.prompt_col]]
        self.items={pid:rubric_items(prompt_meta,pid,trait,args.score_rubric_text_field)
                    for pid in set(self.prompt_ids)}
        for pid,items in self.items.items():
            if not items:raise ValueError(f'Missing {trait} rubric for P{pid}')
            vals=[v for v,_ in items]
            if trait=='organization' and pid=='7' and vals != [0.,1.,2.,3.]:
                raise ValueError(f'P7 requires original rubric keys 0,1,2,3; got {vals}')
            if trait=='organization' and pid=='8' and vals != [1.,2.,3.,4.,5.,6.]:
                raise ValueError(f'P8 requires original rubric keys 1,2,3,4,5,6; got {vals}')
        self.max_candidates=max(map(len,self.items.values()))
        if args.essay_token_budget+args.rubric_token_budget+5>args.max_length:
            raise ValueError('essay_token_budget + rubric_token_budget + 5 > max_length')
        self.max_length=args.max_length
        self.rubric_tokens={}
        self.candidate_positions={}
        self.candidate_raw={}
        self.candidate_resolved={}
        self.resolved_ranges={}
        for pid,items in self.items.items():
            keys=np.array([s for s,_ in items],dtype=np.float64)
            if len(keys)<2 or keys[-1]<=keys[0]:raise ValueError(f'Invalid rubric keys for P{pid}')
            positions=(keys-keys[0])/(keys[-1]-keys[0])
            rng=get_range_for_trait(ranges,pid,trait,fallback)
            lo,hi=float(rng['min']),float(rng['max'])
            self.candidate_positions[pid]=positions.astype(np.float32)
            self.candidate_raw[pid]=keys.astype(np.float32)
            self.candidate_resolved[pid]=(lo+positions*(hi-lo)).astype(np.float32)
            self.resolved_ranges[pid]=(lo,hi)
            self.rubric_tokens[pid]=[]
            for score,text in items:
                rubric=f'Trait: {trait.replace("_"," ")}. Criteria: {text}'
                if args.include_score_number:
                    rubric=f'Trait: {trait.replace("_"," ")}. Score level: {score:g}. Criteria: {text}'
                self.rubric_tokens[pid].append(tokenizer.encode(rubric,add_special_tokens=False,
                                             truncation=True,max_length=args.rubric_token_budget))
        self.essays=[];self.labels=[];self.soft_targets=[];self.masks=[]
        for i,row in self.df.iterrows():
            pid=self.prompt_ids[i]
            desc=prompt_meta.get(pid,{}).get('description') or prompt_text_map.get(pid,'')
            context=f'Prompt description: {desc}. '
            if not args.exclude_prompt_id_in_essay_encoder: context=f'Prompt ID: {pid}. '+context
            essay=f'{context}Essay: {str(row.get(args.text_col,""))}'
            self.essays.append(tokenizer.encode(essay,add_special_tokens=False,truncation=True,
                                                max_length=args.essay_token_budget))
            raw=pd.to_numeric(pd.Series([row.get(trait,np.nan)]),errors='coerce').iloc[0]
            if pd.isna(raw):
                self.labels.append(0.);self.soft_targets.append(np.zeros(self.max_candidates,dtype=np.float32));self.masks.append(0.)
            else:
                lo,hi=self.resolved_ranges[pid]
                g=float(normalize_score(float(raw),lo,hi))
                if not -1e-5<=g<=1+1e-5:raise ValueError(f'P{pid} score {raw} outside resolved range [{lo},{hi}]')
                target=np.zeros(self.max_candidates,dtype=np.float32)
                target[:len(self.items[pid])]=soft_interpolation(np.clip(g,0,1),self.candidate_positions[pid])
                self.labels.append(g);self.soft_targets.append(target);self.masks.append(1.)
    def __len__(self):return len(self.df)
    def __getitem__(self,index):
        pid=self.prompt_ids[index];essay=self.essays[index];items=self.items[pid]
        C=self.max_candidates;L=self.max_length
        ids=torch.full((C,L),self.tokenizer.pad_token_id,dtype=torch.long)
        masks=torch.zeros(C,L,dtype=torch.long)
        essay_masks=torch.zeros(C,L,dtype=torch.float32)
        rubric_masks=torch.zeros(C,L,dtype=torch.float32)
        cmask=torch.zeros(C,dtype=torch.float32)
        values=torch.zeros(C,dtype=torch.float32)
        rubric_vals=torch.zeros(C,dtype=torch.float32)
        mapped_vals=torch.zeros(C,dtype=torch.float32)
        for j,rids in enumerate(self.rubric_tokens[pid]):
            pair=self.tokenizer.build_inputs_with_special_tokens(essay,rids)
            if len(pair)>L:raise RuntimeError('Paired sequence exceeded max_length')
            ids[j,:len(pair)]=torch.tensor(pair)
            masks[j,:len(pair)]=1
            # Segment spans derived from tokenizer's special-token construction,
            # not token_type_ids (DeBERTa typically supplies zeros).
            def find_span(sequence,segment,start=0):
                for position in range(start,len(sequence)-len(segment)+1):
                    if sequence[position:position+len(segment)]==segment:
                        return position
                raise RuntimeError('Tokenizer pair segment could not be located')
            essay_start=find_span(pair,essay)
            essay_end=essay_start+len(essay)
            rubric_start=find_span(pair,rids,essay_end)
            rubric_end=rubric_start+len(rids)
            essay_masks[j,essay_start:essay_end]=1
            rubric_masks[j,rubric_start:rubric_end]=1
            if rubric_masks[j].sum()!=len(rids) or essay_masks[j].sum()!=len(essay):
                raise RuntimeError('Pair segment boundaries inconsistent')
            cmask[j]=1.;values[j]=float(self.candidate_positions[pid][j])
            rubric_vals[j]=float(self.candidate_raw[pid][j])
            mapped_vals[j]=float(self.candidate_resolved[pid][j])
        return dict(input_ids=ids,attention_mask=masks,essay_mask=essay_masks,rubric_mask=rubric_masks,
                    candidate_mask=cmask,candidate_values_norm=values,candidate_values_raw=rubric_vals,
                    candidate_resolved_raw=mapped_vals,labels=torch.tensor(self.labels[index],dtype=torch.float32),
                    label_mask=torch.tensor(self.masks[index],dtype=torch.float32),
                    soft_targets=torch.from_numpy(self.soft_targets[index]),idx=torch.tensor(index,dtype=torch.long))

class SharedRubricLevelScorer(nn.Module):
    """One joint DeBERTa for all pairs, + FiLM conditioning + positive prototype anchors."""
    def __init__(self,essay_model_name='microsoft/deberta-v3-base',prototype_dim=256,prototype_hidden=512,
                 prototype_anchors=11,prototype_alpha=.5,prototype_temperature=.1,dropout=.1,
                 pair_chunk_size=4,trait_cols=None,**unused):
        super().__init__()
        self.essay_encoder=AutoModel.from_pretrained(essay_model_name)
        H=self.essay_encoder.config.hidden_size
        self.trait_cols=list(trait_cols or ['organization'])
        self.pair_projection=nn.Sequential(nn.LayerNorm(3*H),nn.Linear(3*H,prototype_hidden),
                       nn.GELU(),nn.Dropout(dropout),nn.Linear(prototype_hidden,prototype_dim))
        self.rubric_modulation=nn.Sequential(nn.LayerNorm(H),nn.Linear(H,prototype_hidden),
                                             nn.GELU(),nn.Linear(prototype_hidden,2*prototype_dim))
        # Zero initialization makes modulation start from the shared projection.
        nn.init.zeros_(self.rubric_modulation[-1].weight);nn.init.zeros_(self.rubric_modulation[-1].bias)
        self.rubric_prototype_projection=nn.Linear(H,prototype_dim)
        self.anchor_projection=nn.Linear(prototype_dim,prototype_dim)
        self.register_buffer('prototype_centroids',torch.zeros(prototype_anchors,prototype_dim))
        self.register_buffer('prototype_counts',torch.zeros(prototype_anchors))
        self.register_buffer('prototype_ready',torch.tensor(False))
        self.prototype_alpha=float(prototype_alpha)
        self.prototype_temperature=float(prototype_temperature)
        self.pair_chunk_size=int(pair_chunk_size)
        if self.pair_chunk_size<1:raise ValueError('pair_chunk_size must be >=1')
        if self.prototype_temperature<=0 or not 0<=self.prototype_alpha<=1:raise ValueError('Invalid proto hyperparameters')
    def encode_pairs(self,input_ids,attention_mask,essay_mask,rubric_mask,candidate_mask):
        B,C,L=input_ids.shape;valid=candidate_mask.reshape(-1).bool()
        indices=valid.nonzero(as_tuple=False).squeeze(-1)
        flat_ids=input_ids.reshape(B*C,L)
        flat_att=attention_mask.reshape(B*C,L)
        flat_essay=essay_mask.reshape(B*C,L)
        flat_rubric=rubric_mask.reshape(B*C,L)
        zs=[];rs=[]
        for selected in indices.split(self.pair_chunk_size):
            hidden=self.essay_encoder(input_ids=flat_ids[selected],attention_mask=flat_att[selected]).last_hidden_state
            pooled=hidden[:,0]
            em=flat_essay[selected].unsqueeze(-1).to(hidden.dtype)
            rm=flat_rubric[selected].unsqueeze(-1).to(hidden.dtype)
            ev=(hidden*em).sum(1)/em.sum(1).clamp_min(1)
            rv=(hidden*rm).sum(1)/rm.sum(1).clamp_min(1)
            vec=self.pair_projection(torch.cat([pooled,ev,rv],dim=-1))
            gamma,beta=self.rubric_modulation(rv).chunk(2,dim=-1)
            z=F.normalize((1+gamma.float())*vec.float()+beta.float(),dim=-1)
            zs.append(z);rs.append(rv.float())
        Z=torch.zeros(B*C,self.prototype_centroids.shape[-1],device=input_ids.device,dtype=torch.float32)
        R=torch.zeros(B*C,self.essay_encoder.config.hidden_size,device=input_ids.device,dtype=torch.float32)
        if len(indices):
            Z=Z.index_copy(0,indices,torch.cat(zs,dim=0))
            R=R.index_copy(0,indices,torch.cat(rs,dim=0))
        return Z.reshape(B,C,-1),R.reshape(B,C,-1)
    def level_centroids(self,positions):
        anchors=self.prototype_centroids.shape[0]
        loc=positions.clamp(0,1)*(anchors-1)
        lo=loc.floor().long().clamp(0,anchors-1)
        hi=(lo+1).clamp(0,anchors-1)
        weight=(loc-lo).unsqueeze(-1)
        return (1-weight)*self.prototype_centroids[lo]+weight*self.prototype_centroids[hi]
    def forward(self,input_ids,attention_mask,essay_mask,rubric_mask,candidate_mask,candidate_values_norm,
                return_alignment=False,**unused):
        if not bool(self.prototype_ready):raise RuntimeError('Prototype bank empty; call refresh_prototypes first')
        z,rv=self.encode_pairs(input_ids,attention_mask,essay_mask,rubric_mask,candidate_mask)
        ordinal=self.anchor_projection(self.level_centroids(candidate_values_norm))
        semantic=self.rubric_prototype_projection(rv)
        prototypes=F.normalize(self.prototype_alpha*semantic+(1-self.prototype_alpha)*ordinal,dim=-1)
        logits=(z*prototypes).sum(dim=-1)/self.prototype_temperature
        logits=logits.masked_fill(candidate_mask<=.5,-1e4)
        probs=F.softmax(logits.float(),dim=-1)
        prediction=(probs*candidate_values_norm).sum(-1).clamp(0,1)
        result={'preds':prediction.unsqueeze(-1),'level_logits':logits.unsqueeze(1),
                'level_weights':probs.unsqueeze(1)}
        if return_alignment:
            result.update({'projected_evidence':z,'prototype_vectors':prototypes,'rubric_vec':rv,
                           'level_similarity':(z*prototypes).sum(-1)})
        return result

@torch.no_grad()
def refresh_prototypes(model,loader,device,anchors=11,bandwidth=.12):
    """Gold-conditioned anchor bank, strictly SOURCE-TRAIN only.

    For intermediate scores, both neighboring conditioned vectors contribute,
    weighted by the original-rubric soft label. Anchors additionally receive
    Gaussian weights from normalized dataset gold scores.
    """
    was_training=model.training;model.eval()
    sums=torch.zeros(anchors,model.prototype_centroids.shape[-1],device=device,dtype=torch.float64)
    counts=torch.zeros(anchors,device=device,dtype=torch.float64)
    grid=torch.linspace(0,1,anchors,device=device,dtype=torch.float64)
    for batch in loader:
        inp={k:batch[k].to(device) for k in ('input_ids','attention_mask','essay_mask','rubric_mask','candidate_mask')}
        z,_=model.encode_pairs(**inp)
        mask=batch['label_mask'].to(device)>.5
        if not mask.any():continue
        soft=batch['soft_targets'].to(device).double()[mask]
        gold=batch['labels'].to(device).double()[mask]
        # gold-conditioned vector is selected/interpolated from matching rubric branches
        positive=F.normalize((soft.unsqueeze(-1)*z[mask].double()).sum(1),dim=-1)
        w=torch.exp(-.5*((gold[:,None]-grid[None,:])/bandwidth)**2)
        sums+=w.T@positive
        counts+=w.sum(0)
    if (counts<1e-9).any():raise RuntimeError('No source-training support for at least one anchor')
    model.prototype_centroids.copy_(F.normalize((sums/counts[:,None]).float(),dim=-1))
    model.prototype_counts.copy_(counts.float())
    model.prototype_ready.fill_(True)
    model.train(was_training)

def prototype_training_loss(out,batch,device,ce_weight,ordinal_weight,regression_weight,
                            ordinal_margin,attraction_weight):
    mask=batch['label_mask'].to(device)>.5
    target=batch['soft_targets'].to(device).float().unsqueeze(1)
    vals=batch['candidate_values_norm'].to(device).float().unsqueeze(1)
    valid=batch['candidate_mask'].to(device).bool().unsqueeze(1)
    logits=out['level_logits'].float()
    gold=batch['labels'].to(device).float().unsqueeze(-1)
    if not mask.any():
        zero=out['preds'].sum()*0
        return zero,dict(ce=zero,ordinal=zero,mse=zero,attraction=zero)
    ce=(-(target*F.log_softmax(logits,dim=-1)).sum(-1).squeeze(1))[mask].mean()
    margin=ordinal_margin*torch.abs(vals.unsqueeze(-2)-vals.unsqueeze(-1))
    # row positive candidate, column competing candidate
    pair_loss=F.relu(logits.unsqueeze(-2)-logits.unsqueeze(-1)+margin)
    positive=target>1e-7
    negative=valid & ~positive
    weights=target.unsqueeze(-1)*(positive.unsqueeze(-1)&negative.unsqueeze(-2)).float()
    per_essay=(pair_loss*weights).sum((-1,-2))/weights.sum((-1,-2)).clamp_min(1e-9)
    ordinal=per_essay.squeeze(1)[mask].mean()
    mse=F.mse_loss(out['preds'][mask],gold[mask])
    sim=out.get('level_similarity')
    if sim is None:raise ValueError('Training must request return_alignment=True')
    attraction=(target.squeeze(1)*(1-sim)).sum(-1)[mask].mean()
    total=ce_weight*ce+ordinal_weight*ordinal+regression_weight*mse+attraction_weight*attraction
    return total,dict(ce=ce,ordinal=ordinal,mse=mse,attraction=attraction)

def forward_batch(model,batch,device,alignment=False):
    keys=('input_ids','attention_mask','essay_mask','rubric_mask','candidate_mask','candidate_values_norm')
    return model(**{k:batch[k].to(device) for k in keys},return_alignment=alignment)

def evaluate_model(model,loader,ds,args,device):
    model.eval();true=[];pred=[];losses=[];outputs=[]
    with torch.no_grad():
        for batch in loader:
            out=forward_batch(model,batch,device,alignment=False)
            preds=out['preds'][:,0].cpu().numpy()
            for k,index in enumerate(batch['idx'].tolist()):
                if batch['label_mask'][k].item()<.5:continue
                pid=ds.prompt_ids[index];lo,hi=ds.resolved_ranges[pid]
                y=float(batch['labels'][k]);p=float(preds[k])
                true.append(np.clip(round_to_step(denormalize_score(y,lo,hi),args.round_step),lo,hi))
                pred.append(np.clip(round_to_step(denormalize_score(p,lo,hi),args.round_step),lo,hi))
            good=batch['label_mask'].to(device)>.5
            if good.any():
                loss=F.mse_loss(out['preds'][:,0][good],batch['labels'].to(device)[good])
                losses.append(float(loss.item()))
    qwk=float('nan')
    if len(true)>1 and len(set(true))>1:
        qwk=float(cohen_kappa_score(true,pred,weights='quadratic'))
    rmse=float(np.sqrt(mean_squared_error(true,pred))) if len(true) else float('nan')
    return {'loss':float(np.mean(losses)) if losses else float('nan'),
            'mean_qwk':qwk,'mean_rmse':rmse,
            'trait_metrics':{args.trait:{'n':len(true),'qwk':qwk,'rmse':rmse}}}

def predict_to_dataframe(model,loader,ds,args,device):
    model.eval();rows=[]
    with torch.no_grad():
        for batch in loader:
            out=forward_batch(model,batch,device)
            probs=out['level_weights'][:,0].cpu().numpy()
            raw=out['preds'][:,0].cpu().numpy()
            for k,index in enumerate(batch['idx'].tolist()):
                pid=ds.prompt_ids[index];lo,hi=ds.resolved_ranges[pid]
                row=ds.df.iloc[index]
                value=float(denormalize_score(float(raw[k]),lo,hi))
                n=len(ds.items[pid]);gold=pd.to_numeric(pd.Series([row.get(args.trait,np.nan)]),errors='coerce').iloc[0]
                rec={'row_idx':int(index),args.prompt_col:pid,
                     f'target_{args.trait}':float(gold) if pd.notna(gold) else np.nan,
                     f'raw_pred_{args.trait}':value,
                     f'pred_{args.trait}':float(np.clip(round_to_step(value,args.round_step),lo,hi)),
                     f'level_weights_{args.trait}':json.dumps(probs[k,:n].tolist()),
                     f'rubric_levels_{args.trait}':json.dumps(ds.candidate_raw[pid].tolist()),
                     f'resolved_candidate_scores_{args.trait}':json.dumps(ds.candidate_resolved[pid].tolist())}
                for col in (args.id_col,args.text_col):
                    if col in ds.df.columns:rec[col]=row[col]
                rows.append(rec)
    return pd.DataFrame(rows).sort_values('row_idx')

def parse_args():
    p=argparse.ArgumentParser(description=ARCH)
    for v in ('data_path','output_dir','prompt_meta_json','heldout_prompt'):p.add_argument('--'+v,required=True)
    p.add_argument('--trait',choices=list(TRAIT_COLUMNS),default='organization')
    p.add_argument('--seeds',default='12,22,32,42,52');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seed_subdir_template',default='seed_{seed}');p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--sep',default='\t');p.add_argument('--prompt_col',default='essay_set')
    p.add_argument('--text_col',default='essay');p.add_argument('--id_col',default='essay_id')
    p.add_argument('--dev_ratio',type=float,default=.1)
    p.add_argument('--essay_model_name',default='microsoft/deberta-v3-base')
    p.add_argument('--max_length',type=int,default=480)
    p.add_argument('--essay_token_budget',type=int,default=345)
    p.add_argument('--rubric_token_budget',type=int,default=128)
    p.add_argument('--include_score_number',action='store_true')
    p.add_argument('--score_rubric_text_field',default='cross_attention_score_texts')
    p.add_argument('--exclude_prompt_id_in_essay_encoder',action='store_true')
    p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--eval_batch_size',type=int,default=4)
    p.add_argument('--grad_accum_steps',type=int,default=4)
    p.add_argument('--pair_chunk_size',type=int,default=2)
    p.add_argument('--num_epochs',type=int,default=10)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--num_workers',type=int,default=2)
    p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--weight_decay',type=float,default=.01)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--alignment_lr',type=float,default=1e-4)
    p.add_argument('--regression_weight',type=float,default=1.)
    p.add_argument('--match_ce_weight',type=float,default=.25)
    p.add_argument('--ordinal_weight',type=float,default=.1)
    p.add_argument('--ordinal_margin',type=float,default=.2)
    p.add_argument('--attraction_weight',type=float,default=.1)
    p.add_argument('--prototype_dim',type=int,default=256)
    p.add_argument('--prototype_hidden',type=int,default=512)
    p.add_argument('--prototype_anchors',type=int,default=11)
    p.add_argument('--prototype_bandwidth',type=float,default=.12)
    p.add_argument('--prototype_alpha',type=float,default=.5)
    p.add_argument('--prototype_temperature',type=float,default=.1)
    p.add_argument('--prototype_refresh_epochs',type=int,default=1)
    p.add_argument('--prototype_batch_size',type=int,default=2)
    p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--save_split_files',action='store_true')
    p.add_argument('--run_zero_shot_eval',action='store_true')
    return p.parse_args()

def train_one_seed(args):
    set_seed(args.seed);ensure_dir(args.output_dir)
    if args.prototype_anchors<2 or args.prototype_bandwidth<=0 or args.prototype_refresh_epochs<1:
        raise ValueError('Invalid prototype bank parameters')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=pd.read_csv(args.data_path,sep=args.sep)
    df[args.prompt_col]=df[args.prompt_col].map(normalize_prompt_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    meta=load_json(args.prompt_meta_json);meta=meta.get('prompts',meta)
    meta={normalize_prompt_id(k):v for k,v in meta.items()}
    heldout=normalize_prompt_id(args.heldout_prompt)
    source=df[(df[args.prompt_col]!=heldout)&df[args.trait].notna()].copy()
    source=source[source[args.prompt_col].map(lambda pid:bool(rubric_items(meta,pid,args.trait,args.score_rubric_text_field)))].reset_index(drop=True)
    if source.empty:raise ValueError('No source training essays with valid rubrics')
    train,dev=split_source_by_prompt(source,args.prompt_col,args.dev_ratio,args.seed)
    target=df[df[args.prompt_col]==heldout].reset_index(drop=True)
    if target.empty:raise ValueError(f'No heldout prompt {heldout} rows')
    print(f'P{heldout} seed {args.seed} | source train {len(train)} dev {len(dev)} target {len(target)}',flush=True)
    if args.save_split_files:
        d=os.path.join(args.output_dir,'splits');ensure_dir(d)
        train.to_csv(os.path.join(d,'source_train.tsv'),sep='\t',index=False)
        dev.to_csv(os.path.join(d,'source_dev.tsv'),sep='\t',index=False)
        target.to_csv(os.path.join(d,f'heldout_prompt_{heldout}.tsv'),sep='\t',index=False)
    ranges=build_score_ranges_from_hardcoded()
    fallback=build_global_trait_fallback(df,[args.trait])
    prompts=build_prompt_text_map()
    tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    if tok.pad_token_id is None:raise ValueError('Tokenizer needs pad token')
    sets=[PrototypeAESDataset(t,tok,args.trait,meta,prompts,ranges,fallback,args) for t in (train,dev,target)]
    generator=torch.Generator().manual_seed(args.seed)
    loaders=[DataLoader(ds,batch_size=args.batch_size if i==0 else args.eval_batch_size,
               shuffle=i==0,generator=generator if i==0 else None,
               num_workers=args.num_workers,pin_memory=device.type=='cuda') for i,ds in enumerate(sets)]
    proto_loader=DataLoader(sets[0],batch_size=args.prototype_batch_size,shuffle=False,
                            num_workers=args.num_workers,pin_memory=device.type=='cuda')
    model=SharedRubricLevelScorer(essay_model_name=args.essay_model_name,prototype_dim=args.prototype_dim,
        prototype_hidden=args.prototype_hidden,prototype_anchors=args.prototype_anchors,
        prototype_alpha=args.prototype_alpha,prototype_temperature=args.prototype_temperature,
        dropout=args.dropout,pair_chunk_size=args.pair_chunk_size,trait_cols=[args.trait]).to(device)
    refresh_prototypes(model,proto_loader,device,args.prototype_anchors,args.prototype_bandwidth)
    head=[p for n,p in model.named_parameters() if not n.startswith('essay_encoder.')]
    optimizer=torch.optim.AdamW([{'params':model.essay_encoder.parameters(),'lr':args.lr},
                {'params':head,'lr':args.alignment_lr}],weight_decay=args.weight_decay)
    steps=max(1,math.ceil(len(loaders[0])/args.grad_accum_steps)*args.num_epochs)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(steps*args.warmup_ratio),steps)
    use_amp=device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    best=-float('inf');best_epoch=0;stale=0;history=[]
    for epoch in range(1,args.num_epochs+1):
        if epoch>1 and (epoch-1)%args.prototype_refresh_epochs==0:
            refresh_prototypes(model,proto_loader,device,args.prototype_anchors,args.prototype_bandwidth)
        model.train();optimizer.zero_grad(set_to_none=True)
        loss_track=[]
        for step,batch in enumerate(tqdm(loaders[0],desc=f'P{heldout} seed={args.seed} epoch {epoch}'),1):
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):
                out=forward_batch(model,batch,device,alignment=True)
                loss,parts=prototype_training_loss(out,batch,device,args.match_ce_weight,args.ordinal_weight,
                              args.regression_weight,args.ordinal_margin,args.attraction_weight)
            scaler.scale(loss/args.grad_accum_steps).backward()
            loss_track.append(float(loss.detach()))
            if step%args.grad_accum_steps==0 or step==len(loaders[0]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);scheduler.step()
        # Critical: refresh after optimization, BEFORE validation and checkpoint save.
        refresh_prototypes(model,proto_loader,device,args.prototype_anchors,args.prototype_bandwidth)
        dev_metrics=evaluate_model(model,loaders[1],sets[1],args,device)
        history.append({'epoch':epoch,'train_loss':float(np.mean(loss_track)),
                        'dev_mean_qwk':dev_metrics['mean_qwk'],'dev_mean_rmse':dev_metrics['mean_rmse']})
        save_json({'history':history},os.path.join(args.output_dir,'training_history.json'))
        print(format_metrics_for_print('Source Dev',dev_metrics),flush=True)
        qwk=dev_metrics['mean_qwk']
        if best_epoch==0 or (np.isfinite(qwk) and (not np.isfinite(best) or qwk>best)):
            best=float(qwk);best_epoch=epoch;stale=0
            dest=os.path.join(args.output_dir,'best_checkpoint');ensure_dir(dest)
            ckpt={'model_architecture':ARCH,'model_state_dict':model.state_dict(),
                  'essay_model_name':args.essay_model_name,'trait_cols':[args.trait],
                  'heldout_prompt':heldout,'seed':args.seed,
                  'model_config':{k:getattr(args,k) for k in ('prototype_dim','prototype_hidden','prototype_anchors',
                      'prototype_alpha','prototype_temperature','dropout','pair_chunk_size')},
                  'dataset_config':{k:getattr(args,k) for k in ('max_length','essay_token_budget','rubric_token_budget',
                      'score_rubric_text_field','include_score_number','exclude_prompt_id_in_essay_encoder')},
                  'train_config':vars(args)}
            torch.save(ckpt,os.path.join(dest,'best_model.pt'))
            tok.save_pretrained(dest)
            save_json(vars(args),os.path.join(dest,'training_config.json'))
            save_json(ranges,os.path.join(dest,'score_ranges.json'))
            save_json(prompts,os.path.join(dest,'prompt_texts.json'))
            save_json(dev_metrics,os.path.join(dest,'best_dev_metrics.json'))
            shutil.copyfile(args.prompt_meta_json,os.path.join(dest,'prompt_meta_used.json'))
            print('Saved best checkpoint with refreshed source-only prototypes',flush=True)
        else:stale+=1
        if stale>=args.patience:break
    checkpoint=torch.load(os.path.join(args.output_dir,'best_checkpoint','best_model.pt'),map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    final_dev=evaluate_model(model,loaders[1],sets[1],args,device)
    save_json(final_dev,os.path.join(args.output_dir,'final_source_dev_metrics.json'))
    if args.run_zero_shot_eval:
        zero=evaluate_model(model,loaders[2],sets[2],args,device)
        save_json(zero,os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_metrics.json'))
        predict_to_dataframe(model,loaders[2],sets[2],args,device).to_csv(
            os.path.join(args.output_dir,f'zero_shot_heldout_{heldout}_predictions.csv'),index=False)
        print(format_metrics_for_print(f'Zero-shot Held-out P{heldout}',zero),flush=True)
    record={'status':'completed','seed':int(args.seed),'heldout_prompt':heldout,
            'best_epoch':best_epoch,'best_source_dev_mean_qwk':best,
            'final_source_dev_mean_qwk':final_dev['mean_qwk']}
    save_json(record,os.path.join(args.output_dir,'run_summary.json'))
    return record

def main():
    args=parse_args();seeds=[int(x.strip()) for x in args.seeds.split(',') if x.strip()]
    rows=[]
    for seed in seeds:
        run=copy.copy(args);run.seed=seed
        run.output_dir=(args.output_dir.format(seed=seed,heldout_prompt=args.heldout_prompt)
            if '{seed}' in args.output_dir or '{heldout_prompt}' in args.output_dir
            else os.path.join(args.output_dir,args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt)))
        if args.skip_existing and os.path.exists(os.path.join(run.output_dir,'best_checkpoint','best_model.pt')):
            rows.append({'seed':seed,'status':'skipped_existing'});continue
        rows.append(train_one_seed(run))
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if '{seed}' not in args.output_dir and '{heldout_prompt}' not in args.output_dir:
        ensure_dir(args.output_dir)
        pd.DataFrame(rows).to_csv(os.path.join(args.output_dir,'base_multi_seed_summary.csv'),index=False)
        save_json(rows,os.path.join(args.output_dir,'base_multi_seed_summary.json'))
    print('Joint-prototype base training complete.',flush=True)

if __name__=='__main__':main()
