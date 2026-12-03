#!/usr/bin/env python3
"""OA-ESR V51: projected evidence features, BiLSTM, attention and log1p(SUM) statistics.

Fixed PAES cross-prompt training with original essay scores + optional sentence
annotations. Canonical TSV and JSON split IDs determine membership and scores.
Trait-specific annotations.json supplies optional sentence supervision.
Held-out annotations are evaluation-only.

Architecture: [PROMPT]/[TRAIT]/[ESSAY] DeBERTa, [SPAN] sentence vectors,
global sentence Transformer, single positive evidence sigmoid,
LayerNorm(sentence) and 1-to-32D learned evidence-probability embedding without LayerNorm;
concat to 800D, BiLSTM with 768D states, learned attention pooling,
one log1p-transformed positive evidence SUM mass, LayerNorm(pooled), regression MLP.

Long essays: complete sentence-aligned windows, each with prompt+trait prefix;
global sentence self-attention operates over all window-extracted sentence tokens.
Sentence longer than window capacity is truncated and logged (one marker retained).

The companion script assumes the same ../utils.py as the reference training code.
"""
import argparse, copy, io, json, logging, math, os, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import cohen_kappa_score, mean_squared_error, precision_recall_fscore_support
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from utils import (TRAIT_COLUMNS, set_seed, normalize_prompt_id, build_prompt_text_map,
                       build_score_ranges_from_hardcoded, build_global_trait_fallback,
                       get_range_for_trait, normalize_score,
                       denormalize_score, round_to_step)
except ImportError as e:
    raise ImportError('Put oa_esr_v1_base.py in a subfolder adjacent to ../utils.py, as with the reference script.') from e

ARCH='oa_esr_v51_positive_only_sigmoid_project32_no_evidence_ln_bilstm_attention_trates_fixed_paes'
SPECIALS=['[PROMPT]','[TRAIT]','[ESSAY]','[SPAN]']
DEFAULT_TRAIT_DESCRIPTION=('Organization: coherent and logical arrangement of ideas or events; effective sequencing, paragraphing, transitions, and progression; clear introduction, development, and conclusion; weaknesses include repetition, fragmented ideas, abrupt shifts, and disjointed structure.')
NON_RELEVANT={'CONTEXT','NEUTRAL'}


# ASAP prompt grade-level metadata (distinct from observed scores).
# TRATES Appendix I: Grade 7 -> [0,4], Grade 8 -> [0,5], Grade 10 -> [0,6].
ASAP_PROMPT_GRADES = {'1': 8, '2': 10, '3': 10, '4': 10,
                      '5': 8, '6': 10, '7': 7, '8': 10}
TRATES_GRADE_MAX = {7: 4.0, 8: 5.0, 10: 6.0}
TRATES_COMMON_MAX = 6.0


def normalized_training_target(score, lo, hi, pid, mode):
    """Normalize original label; TRATES uses prompt grade-dependent upper bounds.

    Scaling onto [0,1] is an additional implementation choice to preserve the
    existing sigmoid head and MSE loss, mathematically equivalent to scaling
    TRATES's [0,grade_max] scores by the fixed positive constant 1/6.
    """
    fractional = float(normalize_score(score, lo, hi))
    if mode == 'original':
        return fractional
    grade = ASAP_PROMPT_GRADES[pid]
    return fractional * TRATES_GRADE_MAX[grade] / TRATES_COMMON_MAX


def score_from_normalized_prediction(prediction, lo, hi, pid, mode):
    """Invert the training scaling before evaluation on ORIGINAL rubric scores."""
    if mode == 'original':
        fractional = float(prediction)
    else:
        grade = ASAP_PROMPT_GRADES[pid]
        fractional = float(prediction) * TRATES_COMMON_MAX / TRATES_GRADE_MAX[grade]
    return float(denormalize_score(fractional, lo, hi))



def norm_id(value):
    try: return str(int(float(value)))
    except (ValueError,TypeError): return str(value).strip()


def jdump(obj,path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    def sanitize(x):
        if isinstance(x,dict):return {str(k):sanitize(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [sanitize(v) for v in x]
        if isinstance(x,np.generic):return sanitize(x.item())
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    with open(path,'w',encoding='utf-8') as f:json.dump(sanitize(obj),f,indent=2,ensure_ascii=False)


def score_float(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None


def eq_field(a,b):
    if (a is None or (isinstance(a,float) and math.isnan(a))) and (b is None or (isinstance(b,float) and math.isnan(b))):return True
    af,bf=score_float(a),score_float(b)
    if af is not None and bf is not None:return abs(af-bf)<1e-5
    return str(a)==str(b)


def read_json_objects(path):
    try:
        with open(path,encoding='utf-8') as f:obj=json.load(f)
    except Exception as e:raise ValueError(f'Cannot parse annotation file {path}: {e}') from e
    if isinstance(obj,list):return obj
    if isinstance(obj,dict):
        for k in ('annotations','essays','data','records','items'):
            if isinstance(obj.get(k),list):return obj[k]
        if 'essay_id' in obj:return [obj]
        # essay-id keyed mappings
        if obj and all(isinstance(v,dict) for v in obj.values()):return list(obj.values())
    raise ValueError(f'Unsupported annotation JSON structure: {path}')


def discover_annotation_files(root):
    """Root is the selected trait folder, e.g. sentence_annotation_data/ORG."""
    root=Path(root)
    if not root.is_dir():raise FileNotFoundError(root)
    return [(str(pid),'unified',root/f'P{pid}'/'annotations.json')
            for pid in range(1,9) if (root/f'P{pid}'/'annotations.json').is_file()]


class AnnotationRegistry:
    def __init__(self,df,args,output_dir):
        self.by_id={};self.events=[];self.file_rows=[];self.args=args
        self.original={norm_id(row[args.id_col]):row for _,row in df.iterrows()}
        if len(self.original)!=len(df):raise ValueError('Duplicate essay IDs in original data file')
        entries=discover_annotation_files(args.evidence_dir)
        if not entries:logging.warning('No annotations.json found under %s',args.evidence_dir)
        for folder_pid,role,path in entries:
            objects=read_json_objects(path)
            self.file_rows.append({'file':str(path),'prompt':folder_pid,'role':role,'objects':len(objects)})
            for idx,obj in enumerate(objects):
                self.add(obj,folder_pid,role,path,idx)
        self.write(output_dir)

    def issue(self,kind,essay_id,path,detail,level='error'):
        self.events.append({'type':kind,'essay_id':essay_id,'file':str(path),'severity':level,'detail':str(detail)})

    def add(self,obj,folder_pid,role,path,idx):
        if not isinstance(obj,dict):self.issue('non_object',None,path,f'index {idx}');return
        eid=norm_id(obj.get('essay_id'))
        if not re.fullmatch(r'[0-9]+',str(obj.get('essay_id'))):self.issue('invalid_essay_id',eid,path,'noninteger ID');return
        if eid not in self.original:
            self.issue('annotation_not_in_original_data',eid,path,'annotation not in original experiment data; ignored',level='error');return
        src=self.original[eid];errors=[]
        pid=src[self.args.prompt_col]
        for field in ('prompt_id','essay_set'):
            if field in obj and str(obj[field]) != str(pid):errors.append(f'{field} mismatch')
        if not any(k in obj for k in ('prompt_id','essay_set')):errors.append('missing prompt ID')
        if folder_pid!=pid:errors.append('folder prompt mismatch')
        if str(obj.get('trait','')).lower()!=self.args.trait.lower():errors.append('trait mismatch')
        if score_float(obj.get('gold_score')) is None or not eq_field(obj.get('gold_score'),src[self.args.trait]):errors.append('gold_score mismatch or missing')
        for key in ('overall','content','organization','word_choice','sentence_fluency','conventions','prompt_adherence','language','narrativity','style','voice'):
            if key in obj and key in src:
                x,y=score_float(obj[key]),score_float(src[key])
                if x!=y:errors.append(f'{key} score mismatch')
        for key in ('essay','essay_text'):
            if key in obj and obj[key]!=src[self.args.text_col]:errors.append(f'{key} mismatch')
        sentences=obj.get('sentences')
        if not isinstance(sentences,list) or not sentences:errors.append('sentences missing or empty')
        else:
            text=str(src[self.args.text_col]); last=0
            for j,s in enumerate(sentences):
                if not isinstance(s,dict):errors.append(f'sentence {j} not an object');continue
                try:
                    a,b=s['start_char'],s['end_char']
                    if type(a) is not int or type(b) is not int:raise ValueError('noninteger offset')
                except (ValueError,TypeError,KeyError):errors.append(f'sentence {j} invalid offsets');continue
                if a<0 or b>len(text) or b<=a or a<last:
                    errors.append(f'sentence {j} offsets invalid/nonmonotonic [{a},{b})');continue
                if text[a:b]!=str(s.get('text','')):
                    errors.append(f'sentence {j} char-span text differs at [{a},{b})')
                if text[last:a].strip():errors.append(f'sentence {j}: uncovered non-whitespace before span')
                last=b
            if text[last:].strip():errors.append('uncovered non-whitespace at essay end')
        if errors:
            for e in errors:self.issue('annotation_original_mismatch',eid,path,e)
            return
        key=(eid,role)
        if key in self.by_id:
            prior=self.by_id[key]
            if json.dumps(prior['obj'].get('sentences',[]),sort_keys=True)!=json.dumps(obj.get('sentences',[]),sort_keys=True):
                self.issue('duplicate_conflicting_annotation',eid,path,'conflicting duplicate; discarded all annotation records for essay-role')
                prior['conflict']=True
            else:self.issue('duplicate_identical_annotation',eid,path,'identical duplicate; ignored',level='warning')
            return
        self.by_id[key]={'obj':obj,'path':str(path),'conflict':False}

    def write(self,output_dir):
        directory=Path(output_dir)/'data_validation';directory.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(self.events,columns=['type','essay_id','file','severity','detail']).to_csv(directory/'annotation_mismatches.csv',index=False)
        pd.DataFrame(self.file_rows,columns=['file','prompt','role','objects']).to_csv(directory/'annotation_files.csv',index=False)
        summary={'discovered_files':len(self.file_rows),'valid_records':sum(not v['conflict'] for v in self.by_id.values()),
                 'mismatch_count':sum(e['severity']=='error' for e in self.events),'issues_by_type':dict(Counter(e['type'] for e in self.events))}
        jdump(summary,directory/'validation_summary.json')
        if self.args.strict_validation and summary['mismatch_count']:
            raise ValueError(f"{summary['mismatch_count']} annotation validation issues; see {directory}/annotation_mismatches.csv")
        logging.info('Annotation validation: %s',summary)

    def get(self,eid,role):
        """Look up annotation provenance role, not the experimental split."""
        v=self.by_id.get((norm_id(eid),role))
        return v['obj'] if v and not v['conflict'] else None

    def get_for_split(self,eid,split):
        """Split membership is authoritative; target annotations never train."""
        if split in ('none','target_train'):return None,None
        if split not in ('source_train','source_dev','target_test'):raise ValueError(split)
        obj=self.get(eid,'unified')
        return (obj,'unified') if obj is not None else (None,None)


def annotation_sentences(obj,essay):
    if obj:
        return [dict(text=essay[s['start_char']:s['end_char']],start=int(s['start_char']),end=int(s['end_char']),annotation=s)
                for s in obj['sentences']]
    # No labels: consistent sentence heuristic, preserves original characters.
    matches=list(re.finditer(r'\S.*?(?:[.!?]+(?=\s|$)|(?=\n\s*\n)|$)',essay,flags=re.S))
    rows=[dict(text=essay[m.start():m.end()],start=m.start(),end=m.end(),annotation=None)
          for m in matches if essay[m.start():m.end()].strip()]
    return rows or [dict(text=essay,start=0,end=len(essay),annotation=None)]


def annotations_to_targets(obj,ss,policy):
    """Return binary positive evidence targets and original classes for diagnostics."""
    targets=[]; original=[]
    essay_usable=bool(obj) and (policy=='draft' or int(obj.get('evidence_supervision_mask',0) or 0)==1)
    for s in ss:
        a=s['annotation']; target=-100; kind=None
        if essay_usable and a is not None:
            if policy=='draft':
                label=str(a.get('verified_label') or a.get('label') or a.get('proposed_label') or '').upper()
                polarity=str(a.get('verified_polarity') or a.get('polarity') or a.get('organization_polarity') or '').upper()
            else:
                label=str(a.get('verified_label') or '').upper()
                polarity=str(a.get('verified_polarity') or '').upper()
                if a.get('review_status','').lower() not in ('verified','approved','human_verified','reviewed','completed'):
                    label='';polarity=''
            # Only explicit, consistent labels supervise the binary task.
            if label=='SUPPORT' and polarity in ('POSITIVE','NEGATIVE'):
                target=int(polarity=='POSITIVE'); kind=polarity
            elif label in NON_RELEVANT and polarity=='NONE':
                target=0; kind='NONE'
        targets.append(target); original.append(kind)
    return targets,original


class AESDataset(Dataset):
    def __init__(self,df,tokenizer,args,meta,prompt_texts,ranges,fallback,registry,role,diagnostics):
        self.df=df.reset_index(drop=True);self.tok=tokenizer;self.args=args
        self.role=role;self.diagnostics=diagnostics;self.items=[]
        ids={k:tokenizer.convert_tokens_to_ids(k) for k in SPECIALS}
        self.token_ids=ids
        for idx,row in self.df.iterrows():
            eid=norm_id(row[args.id_col]);pid=norm_id(row[args.prompt_col]);essay=str(row[args.text_col]);ann,annotation_role=registry.get_for_split(eid,role)
            ss=annotation_sentences(ann,essay)
            positive_targets,original_classes=annotations_to_targets(ann,ss,args.annotation_policy)
            desc=meta.get(pid,{}).get('description') or prompt_texts.get(pid,'')
            trait_desc=args.trait_description or DEFAULT_TRAIT_DESCRIPTION
            # Source metadata may contain score-level rubric text: do not use it.
            prefix=([tokenizer.cls_token_id,ids['[PROMPT]']]
                    +tokenizer.encode(str(desc),add_special_tokens=False)
                    +[tokenizer.sep_token_id,ids['[TRAIT]']]
                    +tokenizer.encode(trait_desc,add_special_tokens=False)
                    +[tokenizer.sep_token_id,ids['[ESSAY]']])
            usable=args.max_length-len(prefix)-1
            if usable<16:raise ValueError(f'Prompt {pid} and trait input too long: {len(prefix)} prefix tokens')
            windows=[];positions=[];global_index=[];cur=list(prefix);loc=[];w_idx=[]
            truncated=[]
            for j,s in enumerate(ss):
                tokens=tokenizer.encode(s['text'],add_special_tokens=False)
                if len(tokens)+1>usable:
                    truncated.append(j);tokens=tokens[:usable-1]
                chunk=[ids['[SPAN]']]+tokens
                if len(cur)+len(chunk)+1>args.max_length and loc:
                    windows.append(cur+[tokenizer.sep_token_id]);positions.append(loc);global_index.append(w_idx)
                    cur=list(prefix);loc=[];w_idx=[]
                loc.append(len(cur));w_idx.append(j);cur.extend(chunk)
            if loc:windows.append(cur+[tokenizer.sep_token_id]);positions.append(loc);global_index.append(w_idx)
            if args.max_windows>0 and len(windows)>args.max_windows:
                diagnostics.append({'essay_id':eid,'type':'window_cap','detail':f'{len(windows)} windows -> {args.max_windows}; omitted tail sentence evidence'})
                windows=windows[:args.max_windows];positions=positions[:args.max_windows];global_index=global_index[:args.max_windows]
            if truncated:
                diagnostics.append({'essay_id':eid,'type':'long_sentence_truncation','detail':str(truncated)})
            if not windows:raise ValueError(f'No encoded sentences in {eid}')
            indexed=set(j for indices in global_index for j in indices)
            if len(indexed)!=len(ss):
                diagnostics.append({'essay_id':eid,'type':'sentence_coverage','detail':f'{len(indexed)}/{len(ss)} sentences retained'})
            rng=get_range_for_trait(ranges,pid,args.trait,fallback)
            lo,hi=float(rng['min']),float(rng['max'])
            raw=score_float(row.get(args.trait))
            if raw is None:raise ValueError(f'Missing trait score for essay {eid}')
            if raw<lo-1e-4 or raw>hi+1e-4:raise ValueError(f'Gold trait score {raw} out of range [{lo},{hi}] for prompt {pid}, essay {eid}')
            self.items.append({'essay_id':eid,'pid':pid,'windows':windows,'positions':positions,'global':global_index,
                               'num_sentences':len(ss),'positive_targets':positive_targets,'original_classes':original_classes,'label':normalized_training_target(raw,lo,hi,pid,args.score_scaling),
                               'gold':raw,'range':[lo,hi],'annotation':ann is not None,'annotation_role':annotation_role,
                               'sentences':ss})
    def __len__(self):return len(self.items)
    def __getitem__(self,idx):return {**self.items[idx],'idx':idx}


def collate(batch,pad_id):
    b=len(batch);nw=max(len(x['windows']) for x in batch);seq=max(len(w) for x in batch for w in x['windows']);ns=max(x['num_sentences'] for x in batch)
    ids=torch.full((b,nw,seq),pad_id,dtype=torch.long);att=torch.zeros((b,nw,seq),dtype=torch.long)
    pos=torch.full((b,nw,ns),-1,dtype=torch.long);valid=torch.zeros((b,ns),dtype=torch.bool)
    positive=torch.full((b,ns),-100.,dtype=torch.float32)
    labels=torch.zeros((b,1),dtype=torch.float32)
    for i,x in enumerate(batch):
        labels[i,0]=x['label']
        for j,w in enumerate(x['windows']):
            ids[i,j,:len(w)]=torch.tensor(w);att[i,j,:len(w)]=1
            for t,g in zip(x['positions'][j],x['global'][j]):pos[i,j,g]=t;valid[i,g]=True
        positive[i,:len(x['positive_targets'])]=torch.tensor(x['positive_targets'])
    return {'input_ids':ids,'attention_mask':att,'sentence_positions':pos,'sentence_mask':valid,
            'positive_targets':positive,'labels':labels,
            'idx':[x['idx'] for x in batch]}


class OAESR(nn.Module):
    def __init__(self,args,vocab_size):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(args.essay_model_name)
        self.encoder.resize_token_embeddings(vocab_size)
        if args.gradient_checkpointing:self.encoder.gradient_checkpointing_enable()
        h=self.encoder.config.hidden_size
        if h%args.sentence_heads:raise ValueError('hidden size must divide sentence_heads')
        self.sentence_position=nn.Embedding(args.max_sentence_positions,h)
        layer=nn.TransformerEncoderLayer(d_model=h,nhead=args.sentence_heads,dim_feedforward=args.sentence_ffn,
                                         dropout=args.dropout,batch_first=True,activation='gelu',norm_first=False)
        self.sentence_attention=nn.TransformerEncoder(layer,num_layers=args.sentence_layers,
                                                      enable_nested_tensor=False)
        self.positive_head=nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Dropout(args.dropout),nn.Linear(128,1))
        # Direct positive evidence probability; no relevance gate.
        self.sentence_feature_norm=nn.LayerNorm(h)
        self.evidence_feature_projection=nn.Sequential(
            nn.Linear(1,32),nn.GELU())
        # BiLSTM is unchanged except for its new 768+32=800-dimensional input.
        self.evidence_bilstm=nn.LSTM(input_size=h+32,hidden_size=384,num_layers=1,
                                     batch_first=True,bidirectional=True)
        self.bilstm_dropout=nn.Dropout(args.dropout)
        # No gold annotation enters the scoring pathway; only predicted probabilities.
        self.attention_head=nn.Sequential(nn.Linear(768,128),nn.Tanh(),nn.Linear(128,1))
        self.evidence_norm=nn.LayerNorm(768)
        self.regression_head=nn.Sequential(nn.Linear(768+1,256),nn.GELU(),nn.Dropout(args.dropout),
                                           nn.Linear(256,64),nn.GELU(),nn.Dropout(args.dropout),nn.Linear(64,1))

    def forward(self,input_ids,attention_mask,sentence_positions,sentence_mask):
        b,nw,L=input_ids.shape;h=self.encoder.config.hidden_size;device=input_ids.device
        sentence=torch.zeros((b,sentence_mask.shape[1],h),device=device,dtype=torch.float32)
        # Encode only active windows; avoid GPU memory wasted by padded windows.
        for w in range(nw):
            active=attention_mask[:,w,:].any(dim=-1)
            if not bool(active.any()):continue
            activ_idx=active.nonzero(as_tuple=True)[0]
            states=self.encoder(input_ids=input_ids[activ_idx,w,:],attention_mask=attention_mask[activ_idx,w,:]).last_hidden_state
            positions=sentence_positions[activ_idx,w,:]
            exists=positions>=0
            if not bool(exists.any()):continue
            row,col=exists.nonzero(as_tuple=True)
            values=states[row,positions[row,col]].float()
            sentence=sentence.index_put((activ_idx[row],col),values,accumulate=False)
        n=sentence.shape[1]
        if n>self.sentence_position.num_embeddings:raise ValueError(f'{n} sentences exceeds --max_sentence_positions')
        positions=torch.arange(n,device=device)
        contextual=sentence+self.sentence_position(positions).unsqueeze(0)
        contextual=self.sentence_attention(contextual,src_key_padding_mask=~sentence_mask)
        positive_logits=self.positive_head(contextual).squeeze(-1).float()
        positive_probs=torch.sigmoid(positive_logits)*sentence_mask.float()
        sentence_content=self.sentence_feature_norm(contextual.float())
        evidence_probabilities=positive_probs.unsqueeze(-1)
        evidence_features=self.evidence_feature_projection(evidence_probabilities)
        sentence_features=torch.cat([sentence_content,evidence_features],dim=-1)
        # Pack sequences so backward recurrence never sees batch padding.
        # Every essay has >=1 valid sentence (guaranteed by AESDataset).
        lengths=sentence_mask.long().sum(dim=1)
        if bool((lengths<1).any()):raise ValueError('BiLSTM requires at least one valid sentence per essay')
        packed=pack_padded_sequence(sentence_features,lengths.cpu(),batch_first=True,enforce_sorted=False)
        packed_outputs,_=self.evidence_bilstm(packed)
        evidence_sequence,_=pad_packed_sequence(packed_outputs,batch_first=True,total_length=n)
        evidence_sequence=self.bilstm_dropout(evidence_sequence)
        att_logits=self.attention_head(evidence_sequence).squeeze(-1)
        att_logits=att_logits.masked_fill(~sentence_mask,torch.finfo(att_logits.dtype).min)
        att_weights=F.softmax(att_logits,dim=-1)
        att_weights=att_weights*sentence_mask.float()
        att_weights=att_weights/att_weights.sum(dim=-1,keepdim=True).clamp_min(1e-12)
        pooled=(att_weights.unsqueeze(-1)*evidence_sequence).sum(dim=1)
        # One positive evidence SUM mass followed by log1p; no /N.
        stats=torch.log1p(evidence_probabilities.sum(dim=1))
        regression_features=torch.cat([self.evidence_norm(pooled),stats],dim=-1)
        pred=torch.sigmoid(self.regression_head(regression_features).float())
        return {'preds':pred,'positive_logits':positive_logits,'positive_probs':positive_probs,'evidence_stats':stats,
                'pooled_evidence':pooled,'attention_weights':att_weights,
                'sentence_features':sentence_features,'evidence_feature_embeddings':evidence_features,
                'bilstm_sentence_states':evidence_sequence}



def losses(out,batch,args):
    reg=F.mse_loss(out['preds'],batch['labels'])
    mask=(batch['positive_targets']>=0)&batch['sentence_mask']
    evidence=(F.binary_cross_entropy_with_logits(out['positive_logits'][mask],batch['positive_targets'][mask])
              if bool(mask.any()) else out['positive_logits'].sum()*0)
    total=args.regression_weight*reg+args.positive_weight*evidence
    return total,{'total':total.detach().item(),'score':reg.detach().item(),
                  'positive_evidence':evidence.detach().item(),'positive_supervised':int(mask.sum().item())}


def on_device(batch,device):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}


def evaluate(model,loader,dataset,args,device,save_predictions=None,save_sentences=None):
    """Score loss per essay; binary evidence loss per valid labeled sentence."""
    model.eval()
    records=[]; sentence_rows=[]; true=[]; pred=[]; probs=[]
    groups={k:[] for k in ('POSITIVE','NEGATIVE','NONE')}
    score_loss_sum=0.; n_score=0; evidence_sum=0.; n_evidence=0
    with torch.no_grad():
        for cpu in loader:
            batch=on_device(cpu,device)
            out=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
            score_loss_sum+=float(F.mse_loss(out['preds'].float(),batch['labels'].float(),reduction='sum').item())
            n_score+=batch['labels'].numel()
            mask=(batch['positive_targets']>=0)&batch['sentence_mask']
            if bool(mask.any()):
                evidence_sum+=float(F.binary_cross_entropy_with_logits(out['positive_logits'][mask],batch['positive_targets'][mask],reduction='sum').item())
                n_evidence+=int(mask.sum().item())
            for i,k in enumerate(cpu['idx']):
                item=dataset.items[k];lo,hi=item['range']
                raw=score_from_normalized_prediction(float(out['preds'][i,0]),lo,hi,item['pid'],args.score_scaling)
                rounded=float(np.clip(round_to_step(raw,args.round_step),lo,hi))
                records.append({'essay_id':item['essay_id'],'essay_set':item['pid'],'gold_score':item['gold'],
                    'raw_prediction':raw,'prediction':rounded,'normalized_prediction':float(out['preds'][i,0]),
                    'score_scaling':args.score_scaling,'grade_level':ASAP_PROMPT_GRADES.get(item['pid']),
                    'annotation_found':item['annotation'],'annotation_file_role':item['annotation_role'],
                    'sentence_count':item['num_sentences'],'log_positive_mass':float(out['evidence_stats'][i,0])})
                for j,sentence in enumerate(item['sentences']):
                    if not cpu['sentence_mask'][i,j]:continue
                    q=float(out['positive_probs'][i,j]); decision=int(q>=args.positive_threshold)
                    y=int(cpu['positive_targets'][i,j]);kind=item['original_classes'][j]
                    if y>=0:
                        true.append(y);pred.append(decision);probs.append(q)
                        groups[kind].append(decision)
                    if save_sentences:
                        a=sentence.get('annotation') or {}
                        sentence_rows.append({'essay_id':item['essay_id'],'sentence_id':j,'sentence_text':sentence['text'],
                            'start_char':sentence['start'],'end_char':sentence['end'],
                            'annotation_label':a.get('label') or a.get('proposed_label'),
                            'annotation_polarity':a.get('polarity') or a.get('organization_polarity'),
                            'gold_original_polarity':kind,'gold_positive_target':y if y>=0 else None,
                            'positive_prob':q,'non_positive_prob':1-q,'predicted_positive_target':decision,
                            'predicted_evidence':'POSITIVE' if decision else 'NON_POSITIVE',
                            'attention_weight':float(out['attention_weights'][i,j])})
    gold=[r['gold_score'] for r in records];scores=[r['prediction'] for r in records]
    qwk=float(cohen_kappa_score(gold,scores,weights='quadratic')) if len(set(gold))>1 else float('nan')
    score_mean=score_loss_sum/n_score if n_score else float('nan')
    evidence_mean=evidence_sum/n_evidence if n_evidence else None
    total=args.regression_weight*score_mean+args.positive_weight*(evidence_mean if evidence_mean is not None else 0.)
    metrics={'n':len(records),'qwk':qwk,'rmse':float(math.sqrt(mean_squared_error(gold,scores))) if gold else float('nan'),
             'losses':{'total':total,'score':score_mean,'positive_evidence':evidence_mean},'score_scaling':args.score_scaling,
             'loss_aggregation':'score averaged over essays; positive evidence averaged over supervised sentences only',
             'supervised_positive_sentence_count':n_evidence,'positive_threshold':args.positive_threshold,
             'positive_target_counts':{'POSITIVE':sum(true),'NON_POSITIVE':len(true)-sum(true)}}
    if true:
        pr,rc,f,_=precision_recall_fscore_support(true,pred,average='binary',zero_division=0)
        mp,mr,mf,_=precision_recall_fscore_support(true,pred,labels=[0,1],average='macro',zero_division=0)
        metrics['positive_evidence']={'precision':float(pr),'recall':float(rc),'f1':float(f),'macro_precision':float(mp),'macro_recall':float(mr),'macro_f1':float(mf),
            'accuracy':float(np.mean(np.asarray(true)==np.asarray(pred))),
            'brier_score':float(np.mean((np.asarray(probs)-np.asarray(true))**2)),
            'confusion':{'tn':sum(a==0 and b==0 for a,b in zip(true,pred)),'fp':sum(a==0 and b==1 for a,b in zip(true,pred)),
                         'fn':sum(a==1 and b==0 for a,b in zip(true,pred)),'tp':sum(a==1 and b==1 for a,b in zip(true,pred))},
            'by_original_polarity':{k:{'n':len(v),'predicted_positive':sum(v),'predicted_positive_rate':sum(v)/len(v) if v else None} for k,v in groups.items()}}
    if save_predictions:pd.DataFrame(records).to_csv(save_predictions,index=False)
    if save_sentences:pd.DataFrame(sentence_rows).to_csv(save_sentences,index=False)
    return metrics


def load_prompt_meta(path):
    with open(path,encoding='utf-8') as f:raw=json.load(f)
    raw=raw.get('prompts',raw)
    return {norm_id(k):v for k,v in raw.items()}


def load_canonical(args):
    # Quoted TSV: preserve literal text, including whitespace and NA-like strings.
    df=pd.read_csv(args.data_path,sep=args.sep,encoding='utf-8-sig',
                   dtype=str,keep_default_na=False,on_bad_lines='error')
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing canonical column {col}')
    if not df[args.id_col].str.fullmatch(r'[0-9]+').all():raise ValueError('Invalid canonical essay IDs')
    df[args.id_col]=df[args.id_col].map(norm_id)
    if df[args.id_col].duplicated().any():raise ValueError('Duplicate canonical IDs')
    if not df[args.prompt_col].isin(list(ASAP_PROMPT_GRADES)).all():raise ValueError('Invalid canonical prompt IDs')
    for col in TRAIT_COLUMNS:
        if col in df:df[col]=pd.to_numeric(df[col],errors='coerce')
    return df


def load_paes_records(args):
    with open(args.paes_split_ids,encoding='utf-8') as f:raw=json.load(f)
    held=norm_id(args.heldout_prompt)
    if held not in raw:raise ValueError(f'Missing target prompt {held} in split JSON')
    return raw[held]


def load_paes_splits(args, original_df, eligible_df, output_dir, parts):
    """PAES supplies membership only; original data supplies text and scores."""
    held=norm_id(args.heldout_prompt)
    folder=Path(args.paes_split_ids)
    original_ids=original_df[args.id_col].map(norm_id)
    if original_ids.duplicated().any():
        raise ValueError('Duplicate essay IDs in original data')
    original=original_df.set_index(original_ids,drop=False)
    eligible=eligible_df.set_index(eligible_df[args.id_col].map(norm_id),drop=False)
    frames={}; seen={}; audit=[]; summary={}
    for split in ('train','dev','test'):
        path=folder
        part=parts[split]
        if not isinstance(part,list):raise ValueError(f'{split} must contain a list of IDs')
        kept=[]
        for eid_raw in part:
            if not re.fullmatch(r'[0-9]+',str(eid_raw)):raise ValueError(f'Invalid split ID {eid_raw!r}')
            eid=norm_id(eid_raw)
            if eid not in original.index:raise ValueError(f'Unknown canonical essay {eid}')
            pid=original.loc[eid,args.prompt_col]
            if eid in seen:raise ValueError(f'Duplicate/overlapping PAES essay {eid}: {seen[eid]} and {split}')
            seen[eid]=split
            if eid not in original.index:raise ValueError(f'PAES essay {eid} absent from original data: {path}')
            if pid!=norm_id(original.loc[eid,args.prompt_col]):
                raise ValueError(f'Prompt mismatch for PAES essay {eid}: {path}')
            if (split=='test') != (pid==held):
                raise ValueError(f'Cross-prompt split violation: essay {eid}, prompt {pid}, split {split}, heldout {held}')
            status='included' if eid in eligible.index else 'excluded_missing_trait_or_text'
            audit.append({'split':split,'essay_id':eid,'essay_set':pid,'status':status})
            if status=='included':kept.append(eid)
        frames[split]=eligible.loc[kept].reset_index(drop=True).copy()
        summary[split]={'paes_rows':len(part),'included':len(kept),'excluded_missing_trait_or_text':len(part)-len(kept),
                        'included_by_prompt':frames[split][args.prompt_col].value_counts().to_dict()}
    omitted=[eid for eid in eligible.index if eid not in seen]
    summary['eligible_original_ids_not_in_paes']=len(omitted)
    directory=Path(output_dir)/'fixed_paes_splits';directory.mkdir(parents=True,exist_ok=True)
    manifest=pd.DataFrame(audit,columns=['split','essay_id','essay_set','status'])
    manifest_path=directory/'essay_id_manifest.csv'
    if manifest_path.exists():
        old=pd.read_csv(manifest_path,dtype=str,keep_default_na=False)
        if not old.equals(manifest.astype(str)):
            raise ValueError(f'PAES membership changed for existing output directory: {manifest_path}; use a new output directory')
    manifest.to_csv(manifest_path,index=False)
    pd.DataFrame({'essay_id':omitted}).to_csv(directory/'eligible_ids_not_in_paes.csv',index=False)
    jdump({'heldout_prompt':held,'trait':args.trait,'paes_split_ids':str(folder),'counts':summary},directory/'split_summary.json')
    if any(frame.empty for frame in frames.values()):
        raise ValueError(f'Empty eligible PAES split; see {directory}/split_summary.json')
    logging.info('Fixed PAES split summary: %s',summary)
    return frames['train'],frames['dev'],frames['test']


def parse_args():
    p=argparse.ArgumentParser(description='OA-ESR V51: positive-only sigmoid and TRATES scaling with fixed PAES splits')
    for field in ('data_path','output_dir','prompt_meta_json','heldout_prompt','evidence_dir'):p.add_argument('--'+field,required=True)
    p.add_argument('--paes_split_ids',required=True,help='JSON mapping target prompts to train/dev/test ID lists')
    p.add_argument('--validate_only',action='store_true',help='Validate datasets without loading model or tokenizer')
    p.add_argument('--trait',default='organization',choices=list(TRAIT_COLUMNS));p.add_argument('--sep',default='\t')
    p.add_argument('--prompt_col',default='essay_set');p.add_argument('--id_col',default='essay_id');p.add_argument('--text_col',default='essay')
    p.add_argument('--seeds',default='12,22,32,42,52');p.add_argument('--seed_subdir_template',default='seed_{seed}')
    p.add_argument('--essay_model_name',default='microsoft/deberta-v3-base');p.add_argument('--trait_description',default='')
    p.add_argument('--max_length',type=int,default=512);p.add_argument('--max_windows',type=int,default=0,
                   help='0=all windows; positive caps number of windows per essay (logged)')
    p.add_argument('--max_sentence_positions',type=int,default=512);p.add_argument('--sentence_heads',type=int,default=8)
    p.add_argument('--sentence_layers',type=int,default=1);p.add_argument('--sentence_ffn',type=int,default=1536)
    p.add_argument('--batch_size',type=int,default=1);p.add_argument('--eval_batch_size',type=int,default=1)
    p.add_argument('--grad_accum_steps',type=int,default=4);p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--num_epochs',type=int,default=10);p.add_argument('--patience',type=int,default=3)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--alignment_lr',type=float,default=1e-4)
    p.add_argument('--weight_decay',type=float,default=.01);p.add_argument('--warmup_ratio',type=float,default=.1)
    p.add_argument('--max_grad_norm',type=float,default=1.);p.add_argument('--round_step',type=float,default=1.)
    p.add_argument('--regression_weight',type=float,default=1.);p.add_argument('--positive_weight',type=float,default=.5)
    p.add_argument('--score_scaling',choices=['original','trates_grade'],default='trates_grade',
                    help='TRATES grade-conditioned label scaling or original prompt min-max')
    p.add_argument('--positive_threshold',type=float,default=.5)
    p.add_argument('--annotation_policy',choices=['verified','draft'],default='verified',
                   help='verified (default) uses essay mask=1 and verified sentence fields; draft enables proposed labels')
    p.add_argument('--include_target_train_annotations',action='store_true',
                   help='CAUTION: include heldout prompt train annotations in base training; NO target test labels used for train')
    p.add_argument('--strict_validation',action='store_true');p.add_argument('--run_zero_shot_eval',action='store_true')
    p.add_argument('--save_split_files',action='store_true');p.add_argument('--skip_existing',action='store_true')
    p.add_argument('--gradient_checkpointing',action='store_true')
    return p.parse_args()


def run_seed(args,df,meta,prompt_texts,ranges,fallback,registry,fixed_splits):
    seed=args.seed;set_seed(seed)
    held=norm_id(args.heldout_prompt)
    train,dev,target=(frame.copy(deep=True) for frame in fixed_splits)
    source=df[df[args.prompt_col]!=held]
    # Fixed PAES membership shared by every seed; only original-data essays/scores
    # feed the model. Annotation provenance never controls split membership.
    diagnostics=[]
    tok=AutoTokenizer.from_pretrained(args.essay_model_name,use_fast=True)
    tok.add_special_tokens({'additional_special_tokens':SPECIALS})
    # For target evaluation, use the fixed PAES held-out test set. Only target test
    # annotation files can provide evidence evaluation labels; NEVER train from them.
    # Mixed source + optional target few-shot cases need split-aware annotation lookup.
    # Build source and target train datasets separately before combining their items.
    source_train_df=train[train[args.prompt_col].map(norm_id)!=held].reset_index(drop=True)
    target_train_df=train[train[args.prompt_col].map(norm_id)==held].reset_index(drop=True)
    ds_train=AESDataset(source_train_df,tok,args,meta,prompt_texts,ranges,fallback,registry,'source_train',diagnostics)
    if not target_train_df.empty:
        ds_target_train=AESDataset(target_train_df,tok,args,meta,prompt_texts,ranges,fallback,registry,'target_train',diagnostics)
        ds_train.items.extend(ds_target_train.items)
        ds_train.df=pd.concat([ds_train.df,ds_target_train.df],ignore_index=True)
    ds_dev=AESDataset(dev,tok,args,meta,prompt_texts,ranges,fallback,registry,'source_dev',diagnostics)
    ds_test=AESDataset(target,tok,args,meta,prompt_texts,ranges,fallback,registry,'target_test',diagnostics)
    outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    split_coverage={
        'heldout_prompt':held,'seed':seed,
        'source_train_essays':len(source_train_df),'target_train_essays':len(target_train_df),
        'source_dev_essays':len(dev),'target_test_essays':len(target),
        'source_train_annotation_essays':sum(it['annotation'] for it in ds_train.items if it['pid']!=held),
        'source_train_essays_without_annotations':sum(not it['annotation'] for it in ds_train.items if it['pid']!=held),
        'source_dev_annotation_essays':sum(it['annotation'] for it in ds_dev.items),
        'target_train_annotation_essays':sum(it['annotation'] for it in ds_train.items if it['pid']==held),
        'target_test_annotation_essays':sum(it['annotation'] for it in ds_test.items),
        'score_scaling':args.score_scaling,'prompt_grades':ASAP_PROMPT_GRADES,
        'trates_grade_maxima':TRATES_GRADE_MAX,
        'policy':args.annotation_policy,
        'note':'Only eligible essays in the fixed PAES split are used. Annotation provenance never selects additional essays.'
    }
    split_coverage['positive_target_counts_by_split']={
        split:{'POSITIVE':sum(v==1 for it in ds.items for v in it['positive_targets']),
               'NON_POSITIVE':sum(v==0 for it in ds.items for v in it['positive_targets']),
               'masked':sum(v<0 for it in ds.items for v in it['positive_targets'])}
        for split,ds in [('train',ds_train),('dev',ds_dev),('test',ds_test)]}
    split_coverage['original_polarity_counts_by_split']={
        split:dict(Counter(v if v is not None else 'masked' for it in ds.items for v in it['original_classes']))
        for split,ds in [('train',ds_train),('dev',ds_dev),('test',ds_test)]}
    jdump(split_coverage,outdir/'annotation_split_coverage.json')
    logging.info('Annotation split coverage: %s',split_coverage)
    pd.DataFrame(diagnostics,columns=['essay_id','type','detail']).to_csv(outdir/'encoding_warnings.csv',index=False)
    if args.save_split_files:
        sp=outdir/'splits';sp.mkdir(exist_ok=True)
        train.to_csv(sp/'source_train_with_optional_target.tsv',sep='\t',index=False)
        dev.to_csv(sp/'source_dev.tsv',sep='\t',index=False)
        target.to_csv(sp/f'heldout_prompt_{held}.tsv',sep='\t',index=False)
    generator=torch.Generator().manual_seed(seed)
    def loader(ds,train_shuffle=False):return DataLoader(ds,batch_size=args.batch_size if train_shuffle else args.eval_batch_size,
        shuffle=train_shuffle,generator=generator if train_shuffle else None,num_workers=args.num_workers,
        collate_fn=lambda xs:collate(xs,tok.pad_token_id),pin_memory=torch.cuda.is_available())
    ld_train,ld_dev,ld_test=loader(ds_train,True),loader(ds_dev),loader(ds_test)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=OAESR(args,len(tok)).to(device)
    headparams=list(model.sentence_position.parameters())+list(model.sentence_attention.parameters())+list(model.positive_head.parameters())+list(model.evidence_norm.parameters())+list(model.regression_head.parameters())+list(model.attention_head.parameters())+list(model.evidence_bilstm.parameters())+list(model.sentence_feature_norm.parameters())+list(model.evidence_feature_projection.parameters())
    optim=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':args.lr},
                            {'params':headparams,'lr':args.alignment_lr}],weight_decay=args.weight_decay)
    updates=max(1,math.ceil(len(ld_train)/args.grad_accum_steps)*args.num_epochs)
    sched=get_linear_schedule_with_warmup(optim,round(updates*args.warmup_ratio),updates)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best=-float('inf');best_epoch=0;stale=0;history=[]
    for epoch in range(1,args.num_epochs+1):
        model.train();optim.zero_grad(set_to_none=True);tr=[]
        for step,cpu in enumerate(tqdm(ld_train,desc=f'base {held} seed {seed} epoch {epoch}'),1):
            batch=on_device(cpu,device)
            with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                output=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
                total,components=losses(output,batch,args)
            divisor=(args.grad_accum_steps if step<=len(ld_train)-(len(ld_train)%args.grad_accum_steps) or len(ld_train)%args.grad_accum_steps==0
                     else len(ld_train)%args.grad_accum_steps)
            scaler.scale(total/divisor).backward();tr.append(components)
            if step%args.grad_accum_steps==0 or step==len(ld_train):
                scaler.unscale_(optim);torch.nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
                scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True);sched.step()
        devmetrics=evaluate(model,ld_dev,ds_dev,args,device)
        positive_count=sum(x['positive_supervised'] for x in tr)
        train_score=float(np.average([x['score'] for x in tr],weights=[1]*len(tr)))
        train_positive=(sum(x['positive_evidence']*x['positive_supervised'] for x in tr)/positive_count if positive_count else None)
        row={'epoch':epoch,'train_losses':{'total':float(np.mean([x['total'] for x in tr])),
             'score':train_score,'positive_evidence':train_positive},
             'train_loss_note':'total=mean optimized batch objectives; evidence component mean per labeled sentence',
             'train_supervised_positive_sentences':positive_count,'dev':devmetrics}
        history.append(row);jdump(history,outdir/'training_history.json')
        logging.info('seed %d epoch %d | dev QWK %.4f RMSE %.4f | supervised positive-task sentences=%d',
                     seed,epoch,devmetrics['qwk'],devmetrics['rmse'],positive_count)
        # Prefer heldout-source-dev QWK; fall back to lowest dev regression loss when QWK undefined.
        quality=devmetrics['qwk'] if math.isfinite(devmetrics['qwk']) else -devmetrics['losses']['score']
        if quality>best or best_epoch==0:
            best=quality;best_epoch=epoch;stale=0
            ck=outdir/'best_checkpoint';ck.mkdir(exist_ok=True)
            torch.save({'model_state_dict':model.state_dict(),'arch':ARCH,'args':vars(args),'seed':seed,'epoch':epoch,'score_scaling':args.score_scaling},ck/'best_model.pt')
            tok.save_pretrained(str(ck));jdump(devmetrics,ck/'best_dev_metrics.json')
            jdump(vars(args),ck/'training_config.json')
        else:stale+=1
        if stale>=args.patience:break
    if args.run_zero_shot_eval:
        ck=torch.load(outdir/'best_checkpoint'/'best_model.pt',map_location='cpu')
        model.load_state_dict(ck['model_state_dict'])
        metrics=evaluate(model,ld_test,ds_test,args,device,
                         save_predictions=outdir/f'zero_shot_heldout_{held}_predictions.csv',
                         save_sentences=outdir/f'zero_shot_heldout_{held}_sentence_predictions.csv')
        jdump(metrics,outdir/f'zero_shot_heldout_{held}_metrics.json')
    summary={'status':'complete','seed':seed,'heldout_prompt':held,'best_epoch':best_epoch,
             'best_source_dev_selection_metric':best,'source_train':len(source),
             'train_essays':len(train),'dev_essays':len(dev),'test_essays':len(target),
             'annotation_policy':args.annotation_policy,'include_target_train_annotations':args.include_target_train_annotations,
             'score_scaling':args.score_scaling,
             'train_annotation_essays':sum(x['annotation'] for x in ds_train.items),
             'test_annotation_essays':sum(x['annotation'] for x in ds_test.items)}
    jdump(summary,outdir/'run_summary.json')
    if device.type=='cuda':torch.cuda.empty_cache()
    return summary


def main():
    args=parse_args()
    if args.trait!='organization':logging.warning('Architecture is currently intended for Organization; requested trait %s',args.trait)
    if not 0<=args.positive_threshold<=1 or args.positive_weight<0:raise ValueError('Invalid positive threshold or loss weight')
    if args.max_length<32 or args.grad_accum_steps<1:raise ValueError('Invalid max_length or grad_accum_steps')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.include_target_train_annotations:
        raise ValueError('Fixed PAES zero-shot splits cannot include target training annotations')
    base=Path(args.output_dir);base.mkdir(parents=True,exist_ok=True)
    parts=load_paes_records(args)
    df=load_canonical(args)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    original_df=df.copy()
    df=df[df[args.trait].notna() & df[args.text_col].str.strip().ne('')].reset_index(drop=True)
    if args.score_scaling == 'trates_grade':
        unknown=set(df[args.prompt_col].unique())-set(ASAP_PROMPT_GRADES)
        if unknown:raise ValueError(f'No ASAP grade metadata for prompt(s): {sorted(unknown)}')
    if df.empty:raise ValueError('No labelled essays in original dataset')
    fixed_splits=load_paes_splits(args,original_df,df,base,parts)
    registry=AnnotationRegistry(original_df,args,str(base))
    if args.validate_only:return
    meta=load_prompt_meta(args.prompt_meta_json)
    prompts={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[args.trait])
    seeds=[int(k) for k in args.seeds.split(',') if k.strip()]
    summaries=[]
    for seed in seeds:
        curr=copy.copy(args);curr.seed=seed
        curr.output_dir=str(base/args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt))
        if args.skip_existing and (Path(curr.output_dir)/'run_summary.json').exists():
            logging.info('Skip completed seed %d',seed);continue
        summaries.append(run_seed(curr,df,meta,prompts,ranges,fallback,registry,fixed_splits))
    if summaries:pd.DataFrame(summaries).to_csv(base/'base_multi_seed_summary.csv',index=False)
    logging.info('OA-ESR V51 evidence-projected BiLSTM TRATES fixed PAES training finished')

if __name__=='__main__':main()
