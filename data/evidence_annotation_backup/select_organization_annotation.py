#!/usr/bin/env python3
"""Reproducible source-prompt Organization annotation selector.

Defaults: hold out prompt 2, select 60 essays each from prompts 1,7,8,
using near-uniform observed score allocation and varied essay lengths.
No held-out-prompt essays enter the annotation selection.

Example:
  python select_organization_annotation.py \
    --data asap_train_with_all_traits.tsv \
    --rubrics asap_prompt_meta_v4.json \
    --output-dir annotation_source_p2_holdout \
    --base-prompts 1 7 8 --per-prompt 60 --seed 42
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def segment_with_offsets(text):
    """Conservative, deterministic sentence-like spans; never modify source text.

    Paragraph/newline boundaries are kept; punctuation boundaries are heuristic.
    Review the segmentation before entering sentence evidence labels.
    """
    spans = []
    # retain paragraph and line boundaries as potential divisions
    blocks = list(re.finditer(r'[^\r\n]+', text))
    for block in blocks:
        part = block.group()
        # only segment at punctuation followed by whitespace and probable new sentence
        cuts = [0]
        cuts += [m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=["“\'\(]*[A-Z@])', part)]
        cuts.append(len(part))
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = part[a:b]
            lead = len(seg) - len(seg.lstrip())
            tail = len(seg.rstrip())
            start = block.start() + a + lead
            end = block.start() + a + tail
            if end > start:
                spans.append({'sentence_id': len(spans), 'start_char': start,
                              'end_char': end, 'text': text[start:end],
                              'proposed_label': None, 'verified_label': None,
                              'phrase_offsets': [], 'review_status': 'pending'})
    if not spans and text.strip():
        start = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        spans.append({'sentence_id': 0, 'start_char': start, 'end_char': end,
                      'text': text[start:end], 'proposed_label': None,
                      'verified_label': None, 'phrase_offsets': [],
                      'review_status': 'pending'})
    return spans


def choose_balanced(group, n, rng):
    """Score-balanced sampling with length diversity per score.

    Allocate one essay per score in rotating order until n filled or exhausted;
    underrepresented levels are capped at their available count. Within a score,
    diversify by short/mid/long length tertile (round robin).
    """
    pools = {}
    for score, sub in group.groupby('organization', sort=True):
        sub = sub.copy()
        if len(sub) >= 3:
            # rank-based bins avoid qcut failures on repeated lengths
            rank = sub['word_count'].rank(method='first')
            sub['length_bin'] = np.minimum(((rank - 1) * 3 / len(sub)).astype(int), 2)
        else:
            sub['length_bin'] = 1
        bins = {}
        for b, rows in sub.groupby('length_bin'):
            ids = rows.index.to_numpy().copy()
            rng.shuffle(ids)
            bins[int(b)] = list(ids)
        pools[int(score)] = bins
    scores = sorted(pools)
    chosen = []
    per_level = {s: 0 for s in scores}
    next_bin = {s: 0 for s in scores}
    while len(chosen) < n:
        made_progress = False
        # spread score counts as evenly as possible, even if some run out
        for score in sorted(scores, key=lambda s: (per_level[s], s)):
            if len(chosen) >= n:
                break
            bins = pools[score]
            for offset in range(3):
                b = (next_bin[score] + offset) % 3
                if bins.get(b):
                    chosen.append(bins[b].pop())
                    per_level[score] += 1
                    next_bin[score] = (b + 1) % 3
                    made_progress = True
                    break
        if not made_progress:
            break
    return group.loc[chosen].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--rubrics', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, default=Path('organization_annotation_selection'))
    ap.add_argument('--base-prompts', nargs='+', type=int, default=[1, 7, 8])
    ap.add_argument('--heldout-prompt', type=int, default=2)
    ap.add_argument('--per-prompt', type=int, default=60)
    ap.add_argument('--dev-per-prompt', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.heldout_prompt in args.base_prompts:
        ap.error('Held-out prompt cannot also be a source prompt.')
    if args.per_prompt < 1 or not (0 <= args.dev_per_prompt < args.per_prompt):
        ap.error('Require per-prompt >= 1 and 0 <= dev-per-prompt < per-prompt.')
    if len(set(args.base_prompts)) != len(args.base_prompts):
        ap.error('Duplicate base prompt IDs.')
    df = pd.read_csv(args.data, sep='\t', dtype={'essay_id': str}, low_memory=False)
    required = {'essay_id','essay_set','essay','organization'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing TSV columns: {required - set(df.columns)}')
    meta = json.loads(args.rubrics.read_text(encoding='utf-8'))['prompts']
    df['essay_set'] = pd.to_numeric(df['essay_set'], errors='coerce')
    df['organization'] = pd.to_numeric(df['organization'], errors='coerce')
    df = df[df['essay_set'].isin(args.base_prompts)].copy()
    df = df.dropna(subset=['essay','organization'])
    df = df[df['essay'].astype(str).str.strip().ne('')]
    df['word_count'] = df['essay'].astype(str).str.split().str.len()
    df['essay_id'] = df['essay_id'].astype(str)
    if df['essay_id'].duplicated().any():
        raise ValueError('Duplicate essay_id among source essays; resolve before sampling.')
    if not np.all(df['organization'] == np.floor(df['organization'])):
        raise ValueError('Noninteger Organization score encountered.')
    df['organization'] = df['organization'].astype(int)
    rng = np.random.default_rng(args.seed)
    selected = []
    availability = []
    for pid in args.base_prompts:
        rubric = meta.get(str(pid), {}).get('cross_attention_score_texts', {}).get('organization', {})
        if not rubric:
            raise ValueError(f'Missing cross_attention_score_texts.organization for P{pid}')
        group = df[df['essay_set'] == pid].copy()
        if group.empty:
            raise ValueError(f'No usable Organization rows for P{pid}')
        for s, count in group['organization'].value_counts().sort_index().items():
            availability.append({'prompt_id': pid, 'gold_score': int(s), 'available': int(count)})
            if str(s) not in rubric:
                raise ValueError(f'Missing exact P{pid} Organization score {s} rubric in JSON')
        if len(group) < args.per_prompt:
            raise ValueError(f'P{pid}: only {len(group)} eligible, requested {args.per_prompt}')
        sampled = choose_balanced(group, args.per_prompt, rng)
        # independently split stratified by score; do not use dev for training
        sampled = sampled.assign(split='source_train')
        if args.dev_per_prompt:
            # Reserve at least one training example for every selected score.
            counts = sampled['organization'].value_counts()
            eligible = sampled[sampled['organization'].map(counts).gt(1)]
            dev = choose_balanced(eligible, args.dev_per_prompt, rng)
            # If a score has only two sampled essays, never put both in dev.
            keep = []
            remaining = counts.to_dict()
            for ix, drow in dev.iterrows():
                score = int(drow['organization'])
                if remaining[score] > 1:
                    keep.append(ix)
                    remaining[score] -= 1
            if len(keep) < args.dev_per_prompt:
                for ix, drow in eligible.iterrows():
                    score = int(drow['organization'])
                    if len(keep) >= args.dev_per_prompt:
                        break
                    if ix not in keep and remaining[score] > 1:
                        keep.append(ix)
                        remaining[score] -= 1
            if len(keep) != args.dev_per_prompt:
                raise ValueError('Cannot allocate dev while retaining each score in train')
            sampled.loc[keep, 'split'] = 'source_dev'
        sampled['prompt_id'] = pid
        sampled['trait'] = 'organization'
        sampled['gold_score'] = sampled['organization']
        sampled['gold_rubric_text'] = sampled['gold_score'].map(lambda s: rubric[str(s)])
        sampled['rubric_levels_json'] = json.dumps(rubric, ensure_ascii=False)
        sampled['annotation_status'] = 'unannotated'
        selected.append(sampled)
    allsel = pd.concat(selected, ignore_index=True)
    allsel = allsel.sort_values(['prompt_id', 'gold_score', 'essay_id']).reset_index(drop=True)
    if (allsel['prompt_id'] == args.heldout_prompt).any():
        raise RuntimeError('Heldout contamination')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cols = ['essay_id','prompt_id','split','trait','gold_score','word_count',
            'essay','gold_rubric_text','rubric_levels_json','annotation_status']
    allsel[cols].to_csv(out/'source_organization_annotation_essays.csv', index=False)
    jsonl_path = out/'source_organization_annotation_records.jsonl'
    sentence_rows = []
    with jsonl_path.open('w', encoding='utf-8') as fh:
        for row in allsel.itertuples(index=False):
            text = str(row.essay)
            sentences = segment_with_offsets(text)
            for sn in sentences:
                if text[sn['start_char']:sn['end_char']] != sn['text']:
                    raise RuntimeError(f'Offset mismatch: {row.essay_id}')
                sentence_rows.append({'essay_id':row.essay_id, 'prompt_id':row.prompt_id,
                    'split':row.split,'gold_score':row.gold_score,
                    'gold_rubric_text':row.gold_rubric_text,
                    'sentence_id':sn['sentence_id'], 'start_char':sn['start_char'],
                    'end_char':sn['end_char'], 'sentence_text':sn['text'],
                    'proposed_label':'','verified_label':'', 'evidence_phrase':'',
                    'evidence_reason':'', 'review_status':'pending'})
            record = {'essay_id':row.essay_id,'prompt_id':int(row.prompt_id),
                'split':row.split, 'trait':'organization', 'gold_score':int(row.gold_score),
                'essay_text':text, 'essay_sha256':hashlib.sha256(text.encode()).hexdigest(),
                'gold_rubric_text':row.gold_rubric_text,
                'rubric_levels':json.loads(row.rubric_levels_json),
                'annotation_status':'unannotated',
                'evidence_supervision_mask':0, 'sentences':sentences}
            fh.write(json.dumps(record,ensure_ascii=False)+'\n')
    pd.DataFrame(sentence_rows).to_csv(out/'source_organization_annotation_sentences.csv',index=False)
    summary = (allsel.groupby(['prompt_id','split','gold_score']).size()
               .rename('selected').reset_index())
    summary = summary.merge(pd.DataFrame(availability),left_on=['prompt_id','gold_score'],
                            right_on=['prompt_id','gold_score'],how='left')
    summary.to_csv(out/'selection_summary.csv',index=False)
    manifest = {'heldout_prompt':args.heldout_prompt,'source_prompts':args.base_prompts,
        'seed':args.seed,'per_prompt':args.per_prompt,'dev_per_prompt':args.dev_per_prompt,
        'selected_count':len(allsel), 'source_train_count':int((allsel.split=='source_train').sum()),
        'source_dev_count':int((allsel.split=='source_dev').sum()),
        'selected_essay_ids':allsel.essay_id.tolist(),
        'note':'No evidence labels are generated by this selector; all labels await annotation. '
               'All rubric strings copied verbatim from cross_attention_score_texts.organization. '
               'Prompt 2 is excluded entirely. Sentence segmentation is heuristic; review boundaries.'}
    (out/'selection_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved',len(allsel),'essays and',len(sentence_rows),'sentence candidates to',out)
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()

# python3 select_organization_annotation.py \
#     --data asap_train_with_all_traits.tsv \
#     --rubrics asap_prompt_meta_v4.json \
#     --output-dir annotation_org_source_p2_holdout \
#     --base-prompts 1 7 8 --per-prompt 60 --seed 42