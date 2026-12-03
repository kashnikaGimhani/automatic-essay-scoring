#!/usr/bin/env python3
"""OA-ESR V47: projected evidence features, BiLSTM, attention and log1p(SUM) statistics.

Fixed PAES cross-prompt training with original essay scores + optional sentence
annotations. Source-prompt train_annotated AND test_annotated files can
supervise essays assigned to source training by the fixed PAES split.
Held-out prompt test annotations are always evaluation-only.

Architecture: [PROMPT]/[TRAIT]/[ESSAY] DeBERTa, [SPAN] sentence vectors,
global sentence Transformer, relevance sigmoid, conditional binary polarity sigmoid,
LayerNorm(sentence) and 3-to-32D learned evidence-probability embedding without LayerNorm;
concat to 800D, BiLSTM with 768D states, learned attention pooling,
three log1p-transformed SUM evidence masses, LayerNorm(pooled), regression MLP.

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

ARCH='oa_esr_v47_hierarchical_dual_sigmoid_no_context_project32_no_evidence_ln_bilstm_attention_trates_fixed_paes'
SPECIALS=['[PROMPT]','[TRAIT]','[ESSAY]','[SPAN]']
DEFAULT_TRAIT_DESCRIPTION=('Organization: coherent and logical arrangement of ideas or events; effective sequencing, paragraphing, transitions, and progression; clear introduction, development, and conclusion; weaknesses include repetition, fragmented ideas, abrupt shifts, and disjointed structure.')
POLARITIES={'NEGATIVE':0,'POSITIVE':1}
RELEVANT={'SUPPORT'}  # V26B: COUNTER is not a positive relevance label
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
    """Discover prompt_N/train_annotated*.json and test_annotated*.json.

    The train/test portion of a filename describes annotation provenance, NOT
    membership in the model's train/dev/test experimental split.
    """
    root=Path(root); out=[]
    if not root.exists():raise FileNotFoundError(f'Evidence root does not exist: {root}')
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():continue
        match=re.fullmatch(r'(?:prompt[_ -]?|p)?([1-8])',folder.name,re.I)
        if not match:continue
        pid=match.group(1)
        for path in sorted(folder.glob('*.json')):
            stem=path.stem.lower()
            if re.match(r'^train_annotated(?:[_-].*)?$',stem):role='train'
            elif re.match(r'^test_annotated(?:[_-].*)?$',stem):role='test'
            else:continue
            out.append((pid,role,path))
    return out


class AnnotationRegistry:
    def __init__(self,df,args,output_dir):
        self.by_id={};self.events=[];self.file_rows=[];self.args=args
        self.original={norm_id(row[args.id_col]):row for _,row in df.iterrows()}
        if len(self.original)!=len(df):raise ValueError('Duplicate essay IDs in original data file')
        entries=discover_annotation_files(args.evidence_dir)
        if not entries:logging.warning('No train/test annotation JSON found under %s',args.evidence_dir)
        for folder_pid,role,path in entries:
            objects=read_json_objects(path)
            self.file_rows.append({'file':str(path),'prompt':folder_pid,'role':role,'objects':len(objects)})
            for idx,obj in enumerate(objects):
                self.add(obj,folder_pid,role,path,idx)
        # An essay may occur in both annotation-file roles. This is not by itself
        # experimental train/test leakage: ONLY the original-data split controls use.
        # Prefer the train annotation for SOURCE training if both are present.
        train_ids={eid for eid,role in self.by_id if role=='train'}
        test_ids={eid for eid,role in self.by_id if role=='test'}
        for eid in sorted(train_ids & test_ids):
            self.issue('annotation_role_overlap',eid,args.evidence_dir,
                       'both annotation roles available; source train prefers train_annotated; heldout test uses test_annotated',level='warning')
        self.write(output_dir)

    def issue(self,kind,essay_id,path,detail,level='error'):
        self.events.append({'type':kind,'essay_id':essay_id,'file':str(path),'severity':level,'detail':str(detail)})

    def add(self,obj,folder_pid,role,path,idx):
        if not isinstance(obj,dict):self.issue('non_object',None,path,f'index {idx}');return
        eid=norm_id(obj.get('essay_id'))
        if eid not in self.original:
            self.issue('annotation_not_in_original_data',eid,path,'annotation not in original experiment data; ignored',level='warning');return
        src=self.original[eid];errors=[]
        checks={self.args.id_col:obj.get('essay_id'),self.args.prompt_col:obj.get('essay_set',obj.get('prompt_id')),
                self.args.text_col:obj.get('essay',obj.get('essay_text')),
                self.args.trait:obj.get('gold_score',obj.get(self.args.trait))}
        # Verify ALL main original fields contained in annotation; never trust derived target repr.
        for key in list(src.index):
            if key in obj and key not in ('target',):checks[key]=obj[key]
        for key,value in checks.items():
            if value is None and key not in obj and key not in ('gold_score',):
                errors.append(f'missing required original field {key}');continue
            if key in src and not eq_field(src[key],value):
                errors.append(f'{key} mismatch: annotation={str(value)[:100]!r}, original={str(src[key])[:100]!r}')
        if norm_id(obj.get('prompt_id',obj.get('essay_set'))) != norm_id(src[self.args.prompt_col]):
            errors.append('prompt_id does not agree with original prompt column')
        if folder_pid!=norm_id(src[self.args.prompt_col]):errors.append('folder prompt differs from original prompt')
        if str(obj.get('trait','')).lower()!=self.args.trait.lower():errors.append('annotation trait does not match training trait')
        if 'essay_text' in obj and not eq_field(obj['essay_text'],src[self.args.text_col]):errors.append('essay_text mismatch')
        if 'gold_score' not in obj:errors.append('gold_score missing')
        sentences=obj.get('sentences')
        if not isinstance(sentences,list) or not sentences:errors.append('sentences missing or empty')
        else:
            text=str(src[self.args.text_col]); last=-1
            for j,s in enumerate(sentences):
                if not isinstance(s,dict):errors.append(f'sentence {j} not an object');continue
                try:a,b=int(s['start_char']),int(s['end_char'])
                except (ValueError,TypeError,KeyError):errors.append(f'sentence {j} invalid offsets');continue
                if a<0 or b>len(text) or b<=a or a<last:
                    errors.append(f'sentence {j} offsets invalid/nonmonotonic [{a},{b})');continue
                if text[a:b]!=str(s.get('text','')):
                    errors.append(f'sentence {j} char-span text differs at [{a},{b})')
                last=b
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
        """Attach labels only AFTER an essay is assigned its original-data split.

        source_train: either source annotation file; train file wins on overlap.
        source_dev: allow annotation for evaluation only (never optimizer updates).
        target_train: only target prompt train_annotated (optional few-shot mode).
        target_test: only target prompt test_annotated (evaluation only).
        """
        roles={'source_train':('train','test'),
               'source_dev':('train','test'),
               'target_train':('train',),
               'target_test':('test',),
               'none':()}
        if split not in roles:raise ValueError(f'Unknown experimental split: {split}')
        for role in roles[split]:
            result=self.get(eid,role)
            if result is not None:return result,role
        return None,None


def annotation_sentences(obj,essay):
    if obj:
        return [dict(text=str(s['text']),start=int(s['start_char']),end=int(s['end_char']),annotation=s)
                for s in obj['sentences']]
    # No labels: consistent sentence heuristic, preserves original characters.
    matches=list(re.finditer(r'\S.*?(?:[.!?]+(?=\s|$)|(?=\n\s*\n)|$)',essay,flags=re.S))
    rows=[dict(text=essay[m.start():m.end()],start=m.start(),end=m.end(),annotation=None)
          for m in matches if essay[m.start():m.end()].strip()]
    return rows or [dict(text=essay,start=0,end=len(essay),annotation=None)]


def annotations_to_targets(obj,ss,policy):
    yrel=[];ypol=[]
    # evidence_supervision_mask=0 explicitly forbids training on draft annotations by default.
    essay_usable=bool(obj) and (policy=='draft' or int(obj.get('evidence_supervision_mask',0) or 0)==1)
    for s in ss:
        a=s['annotation'];rel=-100;pol=-100
        if essay_usable and a is not None:
            if policy=='draft':
                label=str(a.get('verified_label') or a.get('proposed_label') or '').upper()
                polarity=str(a.get('verified_polarity') or a.get('organization_polarity') or a.get('polarity') or '').upper()
            else:
                label=str(a.get('verified_label') or '').upper()
                polarity=str(a.get('verified_polarity') or '').upper()
                if a.get('review_status','').lower() not in ('verified','approved','human_verified','reviewed','completed'):
                    label='';polarity=''
            # Both losses mask COUNTER; CONTEXT/NEUTRAL supervise relevance only.
            if label == 'SUPPORT':
                rel=1
                pol=POLARITIES.get(polarity,-100)
            elif label in NON_RELEVANT:
                rel=0
        yrel.append(rel);ypol.append(pol)
    return yrel,ypol


class AESDataset(Dataset):
    def __init__(self,df,tokenizer,args,meta,prompt_texts,ranges,fallback,registry,role,diagnostics):
        self.df=df.reset_index(drop=True);self.tok=tokenizer;self.args=args
        self.role=role;self.diagnostics=diagnostics;self.items=[]
        ids={k:tokenizer.convert_tokens_to_ids(k) for k in SPECIALS}
        self.token_ids=ids
        for idx,row in self.df.iterrows():
            eid=norm_id(row[args.id_col]);pid=norm_id(row[args.prompt_col]);essay=str(row[args.text_col]);ann,annotation_role=registry.get_for_split(eid,role)
            ss=annotation_sentences(ann,essay)
            rel,pol=annotations_to_targets(ann,ss,args.annotation_policy)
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
                               'num_sentences':len(ss),'rel':rel,'pol':pol,'label':normalized_training_target(raw,lo,hi,pid,args.score_scaling),
                               'gold':raw,'range':[lo,hi],'annotation':ann is not None,'annotation_role':annotation_role,
                               'sentences':ss})
    def __len__(self):return len(self.items)
    def __getitem__(self,idx):return {**self.items[idx],'idx':idx}


def collate(batch,pad_id):
    b=len(batch);nw=max(len(x['windows']) for x in batch);seq=max(len(w) for x in batch for w in x['windows']);ns=max(x['num_sentences'] for x in batch)
    ids=torch.full((b,nw,seq),pad_id,dtype=torch.long);att=torch.zeros((b,nw,seq),dtype=torch.long)
    pos=torch.full((b,nw,ns),-1,dtype=torch.long);valid=torch.zeros((b,ns),dtype=torch.bool)
    rel=torch.full((b,ns),-100.,dtype=torch.float32);pol=torch.full((b,ns),-100,dtype=torch.long)
    labels=torch.zeros((b,1),dtype=torch.float32)
    for i,x in enumerate(batch):
        labels[i,0]=x['label']
        for j,w in enumerate(x['windows']):
            ids[i,j,:len(w)]=torch.tensor(w);att[i,j,:len(w)]=1
            for t,g in zip(x['positions'][j],x['global'][j]):pos[i,j,g]=t;valid[i,g]=True
        rel[i,:len(x['rel'])]=torch.tensor(x['rel'])
        pol[i,:len(x['pol'])]=torch.tensor(x['pol'])
    return {'input_ids':ids,'attention_mask':att,'sentence_positions':pos,'sentence_mask':valid,
            'relevance_targets':rel,'polarity_targets':pol,'labels':labels,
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
        self.relevance_head=nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Dropout(args.dropout),nn.Linear(128,1))
        self.polarity_head=nn.Sequential(nn.Linear(h,128),nn.GELU(),nn.Dropout(args.dropout),nn.Linear(128,1))
        # V47: separate feature channels (no evidence projection LayerNorm) so the three hierarchical evidence values
        # receive a learned 32-dimensional representation before the BiLSTM.
        # No gold labels enter the score pathway; gradients still flow to both heads.
        self.sentence_feature_norm=nn.LayerNorm(h)
        self.evidence_feature_projection=nn.Sequential(
            nn.Linear(3,32),nn.GELU())
        # BiLSTM is unchanged except for its new 768+32=800-dimensional input.
        self.evidence_bilstm=nn.LSTM(input_size=h+32,hidden_size=384,num_layers=1,
                                     batch_first=True,bidirectional=True)
        self.bilstm_dropout=nn.Dropout(args.dropout)
        # No gold annotation enters the scoring pathway; only predicted probabilities.
        self.attention_head=nn.Sequential(nn.Linear(768,128),nn.Tanh(),nn.Linear(128,1))
        self.evidence_norm=nn.LayerNorm(768)
        self.regression_head=nn.Sequential(nn.Linear(768+3,256),nn.GELU(),nn.Dropout(args.dropout),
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
        rel_logits=self.relevance_head(contextual).squeeze(-1)
        rel=torch.sigmoid(rel_logits).float()*sentence_mask.float()
        pol_logits=self.polarity_head(contextual).squeeze(-1).float()
        pol_probs=torch.sigmoid(pol_logits)
        # Conditional polarity given SUPPORT; all three scoring features are zero for padding.
        # CONTEXT probability is retained for diagnostics only.
        context=(1-rel)*sentence_mask.float()
        positive=rel*pol_probs
        negative=rel*(1-pol_probs)
        sentence_content=self.sentence_feature_norm(contextual.float())
        evidence_probabilities=torch.stack([rel,positive,negative],dim=-1)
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
        # Three SUM evidence masses followed by log1p; no /N.
        stats=torch.log1p(evidence_probabilities.sum(dim=1))
        regression_features=torch.cat([self.evidence_norm(pooled),stats],dim=-1)
        pred=torch.sigmoid(self.regression_head(regression_features).float())
        return {'preds':pred,'rel_logits':rel_logits,'rel_probs':rel,
                'pol_logits':pol_logits,'pol_probs':pol_probs,'joint_probs':torch.stack([rel,context,positive,negative],dim=-1),'evidence_stats':stats,
                'pooled_evidence':pooled,'attention_weights':att_weights,
                'sentence_features':sentence_features,'evidence_feature_embeddings':evidence_features,
                'bilstm_sentence_states':evidence_sequence}



def losses(out,batch,args):
    labels=batch['labels'];reg=F.mse_loss(out['preds'],labels)
    rmask=(batch['relevance_targets']>=0)&batch['sentence_mask']
    pmask=(batch['polarity_targets']>=0)&(batch['relevance_targets']==1)&batch['sentence_mask']
    relevance=(F.binary_cross_entropy_with_logits(out['rel_logits'][rmask],batch['relevance_targets'][rmask])
               if bool(rmask.any()) else out['rel_logits'].sum()*0)
    polarity=(F.binary_cross_entropy_with_logits(out['pol_logits'][pmask],batch['polarity_targets'][pmask].float())
              if bool(pmask.any()) else out['pol_logits'].sum()*0)
    total=args.regression_weight*reg+args.relevance_weight*relevance+args.polarity_weight*polarity
    return total,{'total':total.detach().item(),'score':reg.detach().item(),
                  'relevance':relevance.detach().item(),'polarity':polarity.detach().item(),
                  'relevance_supervised':int(rmask.sum().item()),'polarity_supervised':int(pmask.sum().item())}


def on_device(batch,device):
    return {k:(v.to(device,non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}


def evaluate(model,loader,dataset,args,device,save_predictions=None,save_sentences=None):
    """Evaluate with per-essay score loss and per-*labeled-sentence* evidence losses.

    Prior V26 averaged per-batch evidence losses, including unannotated batches
    with zero loss. Here unlabeled batches do not enter evidence-loss denominators.
    The final total in metrics is a weighted summary of component means; it need
    not equal the mean of training batch objectives (which are optimized per batch).
    """
    model.eval()
    records=[]; sentence_rows=[]
    rel_true=[]; rel_pred=[]; pol_true=[]; pol_pred=[]; joint_true=[]; joint_pred=[]
    rel_prob_all=[]; pol_prob_all=[]
    score_loss_sum=0.; n_score=0
    rel_loss_sum=0.; n_rel=0
    pol_loss_sum=0.; n_pol=0
    with torch.no_grad():
        for cpu in loader:
            batch=on_device(cpu,device)
            out=model(batch['input_ids'],batch['attention_mask'],batch['sentence_positions'],batch['sentence_mask'])
            score_loss_sum+=float(F.mse_loss(out['preds'].float(),batch['labels'].float(),reduction='sum').item())
            n_score+=batch['labels'].numel()
            rmask=(batch['relevance_targets']>=0)&batch['sentence_mask']
            pmask=(batch['polarity_targets']>=0)&(batch['relevance_targets']==1)&batch['sentence_mask']
            if bool(rmask.any()):
                rel_loss_sum+=float(F.binary_cross_entropy_with_logits(
                    out['rel_logits'][rmask].float(),batch['relevance_targets'][rmask].float(),reduction='sum').item())
                n_rel+=int(rmask.sum().item())
            if bool(pmask.any()):
                pol_loss_sum+=float(F.binary_cross_entropy_with_logits(
                    out['pol_logits'][pmask].float(),batch['polarity_targets'][pmask].float(),reduction='sum').item())
                n_pol+=int(pmask.sum().item())
            for i,k in enumerate(cpu['idx']):
                item=dataset.items[k];lo,hi=item['range']
                raw=score_from_normalized_prediction(float(out['preds'][i,0]),lo,hi,item['pid'],args.score_scaling)
                rounded=float(np.clip(round_to_step(raw,args.round_step),lo,hi))
                rec={'essay_id':item['essay_id'],'essay_set':item['pid'],'gold_score':item['gold'],
                     'raw_prediction':raw,'prediction':rounded,'normalized_prediction':float(out['preds'][i,0]),
                     'score_scaling':args.score_scaling,'grade_level':ASAP_PROMPT_GRADES.get(item['pid']),
                     'annotation_found':item['annotation'],'annotation_file_role':item['annotation_role'],
                     'sentence_count':item['num_sentences']}
                stats=out['evidence_stats'][i].detach().cpu().tolist()
                for name,value in zip(('log_relevance_mass','log_positive_mass','log_negative_mass'),stats):
                    rec[name]=value
                records.append(rec)
                for j,sentence in enumerate(item['sentences']):
                    if not cpu['sentence_mask'][i,j]:continue
                    r=float(out['rel_probs'][i,j]);p=float(out['pol_probs'][i,j]); joint=out['joint_probs'][i,j].detach().cpu().tolist()
                    is_support=r>=args.relevance_threshold
                    predicted_polarity=('POSITIVE' if p>=0.5 else 'NEGATIVE') if is_support else 'NONE'
                    yrel=int(cpu['relevance_targets'][i,j]);ypol=int(cpu['polarity_targets'][i,j])
                    if yrel>=0:
                        rel_true.append(yrel);rel_pred.append(int(r>=args.relevance_threshold));rel_prob_all.append(r)
                    if ypol>=0:
                        pol_true.append(ypol);pol_pred.append(int(p>=0.5));pol_prob_all.append(p)
                    if yrel==0 or (yrel==1 and ypol>=0):
                        joint_true.append(0 if yrel==0 else (1 if ypol==1 else 2))
                        joint_pred.append(0 if not is_support else (1 if p>=0.5 else 2))
                    if save_sentences:
                        a=sentence.get('annotation') or {}
                        sentence_rows.append({'essay_id':item['essay_id'],'sentence_id':j,
                            'sentence_text':sentence['text'],
                            'proposed_label':a.get('proposed_label'),
                            'organization_polarity':a.get('organization_polarity'),
                            'gold_relevance':yrel if yrel>=0 else None,
                            'gold_polarity':ypol if ypol>=0 else None,
                            'relevance_prob':r,'none_prob':joint[1],'positive_prob':joint[2],
                            'negative_prob':joint[3],'conditional_positive_prob':p,
                            'conditional_negative_prob':1-p,
                            'predicted_relevance':'SUPPORT' if is_support else 'CONTEXT',
                            'predicted_polarity':predicted_polarity,
                            'gold_effective_polarity':'NONE' if yrel==0 else ('POSITIVE' if ypol==1 else 'NEGATIVE' if ypol==0 else None),
                            'attention_weight':float(out['attention_weights'][i,j])})
    gold=[r['gold_score'] for r in records];pred=[r['prediction'] for r in records]
    qwk=float('nan')
    if len(set(gold))>1:qwk=float(cohen_kappa_score(gold,pred,weights='quadratic'))
    score_mean=score_loss_sum/n_score if n_score else float('nan')
    rel_mean=rel_loss_sum/n_rel if n_rel else None
    pol_mean=pol_loss_sum/n_pol if n_pol else None
    total=(args.regression_weight*score_mean +
           args.relevance_weight*(rel_mean if rel_mean is not None else 0.) +
           args.polarity_weight*(pol_mean if pol_mean is not None else 0.))
    metrics={'n':len(records),'qwk':qwk,
             'rmse':float(math.sqrt(mean_squared_error(gold,pred))) if gold else float('nan'),
             'losses':{'total':total,'score':score_mean,'relevance':rel_mean,'polarity':pol_mean},
             'score_scaling':args.score_scaling,
             'loss_aggregation':'score averaged over essays; relevance/polarity averaged over supervised sentences only',
             'supervised_relevance_sentence_count':n_rel,'supervised_polarity_sentence_count':n_pol,
             'relevance_target_counts':{'negative_0':int(sum(y==0 for y in rel_true)),
                                        'positive_1':int(sum(y==1 for y in rel_true))},
             'polarity_target_counts':{name:int(sum(y==idx for y in pol_true))
                                       for name,idx in POLARITIES.items()}}
    if rel_true:
        pr,rc,f,_=precision_recall_fscore_support(rel_true,rel_pred,labels=[0,1],average='binary',zero_division=0)
        metrics['relevance']={'precision':float(pr),'recall':float(rc),'f1':float(f),
                              'predicted_positive_count':int(sum(rel_pred)),
                              'predicted_negative_count':int(len(rel_pred)-sum(rel_pred))}
        metrics['relevance']['confusion']={
            'tn':int(sum(y==0 and p==0 for y,p in zip(rel_true,rel_pred))),
            'fp':int(sum(y==0 and p==1 for y,p in zip(rel_true,rel_pred))),
            'fn':int(sum(y==1 and p==0 for y,p in zip(rel_true,rel_pred))),
            'tp':int(sum(y==1 and p==1 for y,p in zip(rel_true,rel_pred)))}
    if pol_true:
        pr,rc,f,_=precision_recall_fscore_support(pol_true,pol_pred,labels=[0,1],average='macro',zero_division=0)
        metrics['polarity']={'evaluation_scope':'gold SUPPORT with binary polarity labels, independent of predicted relevance gate','macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f)}
    if joint_true:
        pr,rc,f,_=precision_recall_fscore_support(joint_true,joint_pred,labels=[0,1,2],average='macro',zero_division=0)
        metrics['joint_evidence']={'classes':['CONTEXT','SUPPORT_POSITIVE','SUPPORT_NEGATIVE'],
                                   'n':len(joint_true),'macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f),
                                   'confusion':[[sum(a==i and b==j for a,b in zip(joint_true,joint_pred)) for j in range(3)] for i in range(3)]}
    if save_predictions:pd.DataFrame(records).to_csv(save_predictions,index=False)
    if save_sentences:pd.DataFrame(sentence_rows).to_csv(save_sentences,index=False)
    return metrics


def load_prompt_meta(path):
    with open(path,encoding='utf-8') as f:raw=json.load(f)
    raw=raw.get('prompts',raw)
    return {norm_id(k):v for k,v in raw.items()}


# CTS arrange_data.py: raw PAES scores are not ASAP++ trait labels for P1-P6.
REPAIR_IDS = {'10534', '10535'}
CTS_RAW_TRAITS = {
    '7': ('content','organization','style','conventions'),
    '8': ('content','organization','voice','word_choice','sentence_fluency','conventions'),
}
CTS_ATTRIBUTE_TRAITS = ('overall','content','prompt_adherence','language','narrativity')


def read_literal_tsv(path, sep='\t', repair_ids=(), encodings=('utf-8-sig',)):
    """CTS reads physical lines and splits on tabs; essay quotes are literal."""
    path=Path(path)
    for encoding in encodings:
        try:
            with path.open(encoding=encoding, newline='') as f:
                header=f.readline().rstrip('\r\n').split(sep)
                if len(set(header))!=len(header):raise ValueError(f'Duplicate columns: {path}')
                rows=[]; damaged={}
                for number,line in enumerate(f,2):
                    if not line.strip():continue
                    fields=line.rstrip('\r\n').split(sep)
                    if len(fields)!=len(header):
                        eid=norm_id(fields[0])
                        if eid not in repair_ids or len(fields)!=28 or fields[1]!='4' or eid in damaged:
                            raise ValueError(f'Unexpected malformed row {number} in {path}: {len(fields)} fields')
                        damaged[eid]=fields
                        continue
                    rows.append(fields)
            return pd.DataFrame(rows,columns=header),damaged
        except UnicodeDecodeError:
            if encoding==encodings[-1]:raise


def paes_gold(row):
    pid=norm_id(row['essay_set'])
    result={'overall':score_float(row['domain1_score'])}
    if pid in CTS_RAW_TRAITS:
        third=any(str(row.get(f'rater3_trait{i}','')).strip() for i in range(1,7))
        for i,trait in enumerate(CTS_RAW_TRAITS[pid],1):
            a=score_float(row.get(f'rater1_trait{i}'));b=score_float(row.get(f'rater2_trait{i}'))
            c=score_float(row.get(f'rater3_trait{i}'))
            result[trait]=(2*c if c is not None else None) if pid=='8' and third else (a+b if a is not None and b is not None else None)
    return result


def load_paes_records(args):
    folder=Path(args.paes_split_dir)/norm_id(args.heldout_prompt)
    parts={};seen=set()
    for split in ('train','dev','test'):
        path=folder/f'{split}.tsv'
        part,_=read_literal_tsv(path,encodings=('utf-8-sig','latin-1'))
        for col in ('essay_id','essay_set','essay','domain1_score'):
            if col not in part:raise ValueError(f'Missing PAES column {col}: {path}')
        for eid,pid in part[['essay_id','essay_set']].itertuples(index=False,name=None):
            if not re.fullmatch(r'[0-9]+(?:\.0+)?',eid.strip()):raise ValueError(f'Invalid PAES ID {eid!r}')
            eid=norm_id(eid);pid=norm_id(pid)
            if eid in seen:raise ValueError(f'Duplicate/overlapping PAES ID {eid}')
            seen.add(eid)
            if (split=='test')!=(pid==norm_id(args.heldout_prompt)):raise ValueError(f'Cross-prompt violation: {eid}, {pid}, {split}')
        parts[split]=part
    return parts



def read_original_pandas(path, sep='\t'):
    """Remove only the known malformed physical records before legacy Pandas parsing.

    Never reconstruct valid fields from split strings: keep their original quoting,
    whitespace and line endings so Pandas interprets them just as in V33.
    """
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        header=f.readline()
        columns=header.rstrip('\r\n').split(sep)
        if len(set(columns))!=len(columns):raise ValueError(f'Duplicate columns: {path}')
        kept=[header];damaged={};expected_ids=[]
        for number,line in enumerate(f,2):
            if not line.strip():
                kept.append(line);continue
            fields=line.rstrip('\r\n').split(sep)
            eid=norm_id(fields[0])
            if len(fields)!=len(columns):
                if eid not in REPAIR_IDS or len(fields)!=28 or fields[1]!='4' or eid in damaged:
                    raise ValueError(f'Unexpected malformed row {number} in {path}: {len(fields)} fields')
                damaged[eid]=fields
                continue
            kept.append(line)
            expected_ids.append(eid)
    # Exactly the V33 read_csv options, on unchanged valid physical records.
    df=pd.read_csv(io.StringIO(''.join(kept)),sep=sep,low_memory=False)
    if 'essay_id' not in df or df['essay_id'].map(norm_id).tolist()!=expected_ids:
        raise ValueError('Pandas record boundaries differ from valid physical rows; inspect original TSV')
    return df,damaged


def load_and_audit_original(args, parts, output_dir):
    df,damaged=read_original_pandas(args.data_path,args.sep)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    original_ids=df[args.id_col].map(norm_id)
    if original_ids.duplicated().any():raise ValueError('Duplicate original IDs')
    if set(damaged)&set(original_ids):raise ValueError('Damaged ID also occurs in valid original rows')
    directory=Path(output_dir)/'data_validation';directory.mkdir(parents=True,exist_ok=True)
    lookup={norm_id(r['essay_id']):(split,r) for split,part in parts.items() for r in part.to_dict('records')}
    repairs=[];new=[]
    for eid,fields in damaged.items():
        if eid not in lookup:raise ValueError(f'Cannot recover {eid}: absent from PAES')
        split,r=lookup[eid]
        if norm_id(r['essay_set'])!='4':raise ValueError(f'Unexpected PAES repair prompt for {eid}')
        gold=paes_gold(r)
        if gold['overall'] is None or not r['essay'].strip():raise ValueError(f'Missing PAES repair fields for {eid}')
        row={c:np.nan for c in df.columns}
        row.update({args.id_col:int(eid) if pd.api.types.is_numeric_dtype(df[args.id_col]) else eid,
                    args.prompt_col:4 if pd.api.types.is_numeric_dtype(df[args.prompt_col]) else '4',
                    args.text_col:r['essay']})
        for key,value in gold.items():
            if key in row:row[key]=value
        new.append(row)
        repairs.append({'essay_id':eid,'split':split,'essay_set':'4','overall':gold['overall'],
                        'text_matches_malformed_raw':fields[2]==r['essay'],
                        'unavailable_traits':'content,prompt_adherence,language,narrativity',
                        'source':'PAES domain1_score and essay'})
    if new:df=pd.concat([df,pd.DataFrame(new,columns=df.columns)],ignore_index=True)
    # Match V33: leave Pandas-inferred fields alone; normalize only prompt and
    # selected trait in main. Use normalized IDs for the audit index only.
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    original=df.set_index(df[args.id_col].map(norm_id),drop=False)
    mismatches=[];counts=Counter();fatal=[]
    def issue(eid,split,pid,field,a,b):
        counts[field]+=1
        mismatches.append({'essay_id':eid,'split':split,'essay_set':pid,'field':field,'original':a,'paes':b})
    for eid,(split,r) in lookup.items():
        pid=norm_id(r['essay_set'])
        if eid not in original.index:
            issue(eid,split,pid,'missing_original','','present');fatal.append(eid);continue
        old=original.loc[eid]
        if old[args.prompt_col]!=pid:
            issue(eid,split,pid,'essay_set',old[args.prompt_col],pid);fatal.append(eid)
        if old[args.text_col]!=r['essay']:
            issue(eid,split,pid,'essay',old[args.text_col],r['essay'])
        for field,value in paes_gold(r).items():
            if field not in old or value is None:continue
            if not eq_field(old[field],value):issue(eid,split,pid,field,old[field],value)
    for eid in original.index:
        if eid not in lookup:issue(eid,'',original.loc[eid,args.prompt_col],'missing_paes','present','')
    pd.DataFrame(mismatches,columns=['essay_id','split','essay_set','field','original','paes']).to_csv(directory/'paes_record_mismatches.csv',index=False)
    pd.DataFrame(repairs,columns=['essay_id','split','essay_set','overall','text_matches_malformed_raw','unavailable_traits','source']).to_csv(directory/'paes_repaired_records.csv',index=False)
    jdump({'original_rows_after_repair':len(df),'paes_rows':len(lookup),'repaired_ids':sorted(damaged),
           'mismatch_counts_by_field':dict(counts),'fatal_id_or_prompt_errors':len(fatal),
           'comparison_scope':'Exact essay text, prompt, overall, CTS raw P7/P8 traits; P1-P6 traits unavailable in PAES.',
           'original_parser':'V33 pandas read_csv after isolating known malformed physical rows',
           'policy':'Preserve legacy Pandas values for valid records; only known malformed records replaced.'},directory/'paes_record_audit.json')
    if fatal:raise ValueError(f'PAES ID/prompt mismatches: {len(fatal)}; see {directory}/paes_record_mismatches.csv')
    logging.info('PAES record audit: repaired %s; mismatches %s',sorted(damaged),dict(counts))
    return df


def load_paes_splits(args, original_df, eligible_df, output_dir, parts):
    """PAES supplies membership only; original data supplies text and scores."""
    held=norm_id(args.heldout_prompt)
    folder=Path(args.paes_split_dir)/held
    original_ids=original_df[args.id_col].map(norm_id)
    if original_ids.duplicated().any():
        raise ValueError('Duplicate essay IDs in original data')
    original=original_df.set_index(original_ids,drop=False)
    eligible=eligible_df.set_index(eligible_df[args.id_col].map(norm_id),drop=False)
    frames={}; seen={}; audit=[]; summary={}
    for split in ('train','dev','test'):
        path=folder/f'{split}.tsv'
        if not path.is_file():raise FileNotFoundError(f'Missing PAES split: {path}')
        part=parts[split]
        kept=[]
        for eid_raw,pid_raw in part[['essay_id','essay_set']].itertuples(index=False,name=None):
            if not re.fullmatch(r'[0-9]+(?:\.0+)?',eid_raw.strip()):
                raise ValueError(f'Invalid PAES essay ID {eid_raw!r} in {path}')
            eid=norm_id(eid_raw);pid=norm_id(pid_raw)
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
    jdump({'heldout_prompt':held,'trait':args.trait,'paes_folder':str(folder),'counts':summary},directory/'split_summary.json')
    if any(frame.empty for frame in frames.values()):
        raise ValueError(f'Empty eligible PAES split; see {directory}/split_summary.json')
    logging.info('Fixed PAES split summary: %s',summary)
    return frames['train'],frames['dev'],frames['test']


def parse_args():
    p=argparse.ArgumentParser(description='OA-ESR V47: hierarchical dual sigmoid and TRATES scaling with fixed PAES splits')
    for field in ('data_path','output_dir','prompt_meta_json','heldout_prompt','evidence_dir'):p.add_argument('--'+field,required=True)
    p.add_argument('--paes_split_dir',required=True,help='PAES-data root containing numbered heldout-prompt folders')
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
    p.add_argument('--regression_weight',type=float,default=1.);p.add_argument('--relevance_weight',type=float,default=.5)
    p.add_argument('--score_scaling',choices=['original','trates_grade'],default='trates_grade',
                    help='TRATES grade-conditioned label scaling or original prompt min-max')
    p.add_argument('--polarity_weight',type=float,default=.5);p.add_argument('--relevance_threshold',type=float,default=.5)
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
        'source_train_annotations_from_train_annotated':sum(it['annotation_role']=='train' for it in ds_train.items if it['pid']!=held),
        'source_train_annotations_from_test_annotated':sum(it['annotation_role']=='test' for it in ds_train.items if it['pid']!=held),
        'source_train_essays_without_annotations':sum(not it['annotation'] for it in ds_train.items if it['pid']!=held),
        'source_dev_annotation_essays':sum(it['annotation'] for it in ds_dev.items),
        'target_train_annotation_essays':sum(it['annotation'] for it in ds_train.items if it['pid']==held),
        'target_test_annotation_essays':sum(it['annotation'] for it in ds_test.items),
        'score_scaling':args.score_scaling,'prompt_grades':ASAP_PROMPT_GRADES,
        'trates_grade_maxima':TRATES_GRADE_MAX,
        'policy':args.annotation_policy,
        'note':'Only eligible essays in the fixed PAES split are used. Annotation provenance never selects additional essays.'
    }
    split_coverage['relevance_target_counts_by_split']={
        split:{'positive_1':sum(v==1 for it in ds.items for v in it['rel']),
               'negative_0':sum(v==0 for it in ds.items for v in it['rel']),
               'masked':sum(v<0 for it in ds.items for v in it['rel'])}
        for split,ds in [('train',ds_train),('dev',ds_dev),('test',ds_test)]}
    split_coverage['polarity_target_counts_by_split']={
        split:{'POSITIVE':sum(v==1 for it in ds.items for v in it['pol']),
               'NEGATIVE':sum(v==0 for it in ds.items for v in it['pol']),
               'masked':sum(v<0 for it in ds.items for v in it['pol'])}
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
    headparams=list(model.sentence_position.parameters())+list(model.sentence_attention.parameters())+list(model.relevance_head.parameters())+list(model.polarity_head.parameters())+list(model.evidence_norm.parameters())+list(model.regression_head.parameters())+list(model.attention_head.parameters())+list(model.evidence_bilstm.parameters())+list(model.sentence_feature_norm.parameters())+list(model.evidence_feature_projection.parameters())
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
        rel_count=sum(x['relevance_supervised'] for x in tr)
        pol_count=sum(x['polarity_supervised'] for x in tr)
        # The optimizer still uses per-batch weighted objectives, unchanged from V26.
        # Diagnostic losses are now weighted by valid label counts across batches.
        train_score=float(np.average([x['score'] for x in tr],weights=[1]*len(tr)))
        train_rel=(sum(x['relevance']*x['relevance_supervised'] for x in tr)/rel_count
                   if rel_count else None)
        train_pol=(sum(x['polarity']*x['polarity_supervised'] for x in tr)/pol_count
                   if pol_count else None)
        row={'epoch':epoch,
             'train_losses':{'total':float(np.mean([x['total'] for x in tr])),
                             'score':train_score,'relevance':train_rel,'polarity':train_pol},
             'train_loss_note':'total=mean optimized batch objectives; evidence component means per labeled sentence',
             'train_supervised_relevance_sentences':rel_count,
             'train_supervised_polarity_sentences':pol_count,
             'dev':devmetrics}
        history.append(row);jdump(history,outdir/'training_history.json')
        logging.info('seed %d epoch %d | dev QWK %.4f RMSE %.4f | annotated training rel=%d pol=%d',
                     seed,epoch,devmetrics['qwk'],devmetrics['rmse'],row['train_supervised_relevance_sentences'],row['train_supervised_polarity_sentences'])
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
    if args.max_length<32 or args.grad_accum_steps<1:raise ValueError('Invalid max_length or grad_accum_steps')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.include_target_train_annotations:
        raise ValueError('Fixed PAES zero-shot splits cannot include target training annotations')
    base=Path(args.output_dir);base.mkdir(parents=True,exist_ok=True)
    parts=load_paes_records(args)
    df=load_and_audit_original(args,parts,base)
    for col in (args.id_col,args.prompt_col,args.text_col,args.trait):
        if col not in df:raise ValueError(f'Missing original data field {col}')
    df[args.prompt_col]=df[args.prompt_col].map(norm_id)
    df[args.trait]=pd.to_numeric(df[args.trait],errors='coerce')
    original_df=df.copy()
    df=df[df[args.trait].notna() & df[args.text_col].notna()].reset_index(drop=True)
    if args.score_scaling == 'trates_grade':
        unknown=set(df[args.prompt_col].unique())-set(ASAP_PROMPT_GRADES)
        if unknown:raise ValueError(f'No ASAP grade metadata for prompt(s): {sorted(unknown)}')
    if df.empty:raise ValueError('No labelled essays in original dataset')
    meta=load_prompt_meta(args.prompt_meta_json)
    prompts={norm_id(k):v for k,v in build_prompt_text_map().items()}
    ranges=build_score_ranges_from_hardcoded();fallback=build_global_trait_fallback(df,[args.trait])
    fixed_splits=load_paes_splits(args,original_df,df,base,parts)
    registry=AnnotationRegistry(df,args,str(base))
    seeds=[int(k) for k in args.seeds.split(',') if k.strip()]
    summaries=[]
    for seed in seeds:
        curr=copy.copy(args);curr.seed=seed
        curr.output_dir=str(base/args.seed_subdir_template.format(seed=seed,heldout_prompt=args.heldout_prompt))
        if args.skip_existing and (Path(curr.output_dir)/'run_summary.json').exists():
            logging.info('Skip completed seed %d',seed);continue
        summaries.append(run_seed(curr,df,meta,prompts,ranges,fallback,registry,fixed_splits))
    if summaries:pd.DataFrame(summaries).to_csv(base/'base_multi_seed_summary.csv',index=False)
    logging.info('OA-ESR V47 evidence-projected BiLSTM TRATES fixed PAES training finished')

if __name__=='__main__':main()
