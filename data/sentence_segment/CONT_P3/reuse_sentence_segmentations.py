#!/usr/bin/env python3
"""Reuse verified sentence boundaries from existing annotations.

Example:
 python3 reuse_sentence_segmentations.py \
   --input balanced_essays.json \
   --annotations-root sentence_annotation \
   --prompts P1 \
   --output-dir segmentation_outputs
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_records(path):
    """Read a JSON array, single JSON object, JSONL, or common wrapped arrays."""
    raw = path.read_text(encoding='utf-8-sig')
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = []
        for n, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}: invalid JSON/JSONL on line {n}: {exc}') from exc
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if 'essay_id' in data:
            return [data]
        for key in ('essays', 'annotations', 'data', 'records', 'items', 'results'):
            if isinstance(data.get(key), list):
                return [x for x in data[key] if isinstance(x, dict)]
    raise ValueError(f'{path}: expected array, essay object, or wrapped array')


def normalized_id(value):
    return str(value).strip() if value is not None else None


def get_text(record):
    for k in ('essay_text', 'essay'):
        if isinstance(record.get(k), str):
            return record[k]
    return None


def clean_segmentation(record, essay_text):
    """Return boundaries only if every character span matches the target text.

    Non-whitespace cannot be omitted or overlapped. Gaps consisting solely of
    whitespace are allowed (e.g. spaces or newlines between sentences).
    """
    sentences = record.get('sentences')
    if not isinstance(sentences, list) or not sentences:
        return None, 'missing_sentences'
    result = []
    last_end = 0
    for index, sent in enumerate(sentences):
        if not isinstance(sent, dict):
            return None, 'invalid_sentence_object'
        start, end, value = sent.get('start_char'), sent.get('end_char'), sent.get('text')
        if (type(start) is not int or type(end) is not int or not isinstance(value, str)
                or not (0 <= start < end <= len(essay_text))):
            return None, 'invalid_offsets'
        if start < last_end:
            return None, 'overlapping_offsets'
        if essay_text[last_end:start].strip():
            return None, 'uncovered_nonwhitespace'
        if essay_text[start:end] != value:
            return None, 'text_offset_mismatch'
        result.append({'sentence_id': index, 'text': value,
                       'start_char': start, 'end_char': end})
        last_end = end
    if essay_text[last_end:].strip():
        return None, 'uncovered_nonwhitespace'
    return result, None


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Balanced, non-annotated essay JSON')
    parser.add_argument('--annotations-root', required=True, type=Path,
                        help='Root containing trait/prompt annotation directories')
    parser.add_argument('--prompts', required=True, nargs='+', type=str.upper,
                        help='Prompt folder names to scan, e.g. P1 or P1 P2 P7')
    parser.add_argument('--output-dir', default=Path('segmentation_outputs'), type=Path)
    args = parser.parse_args()

    originals = load_records(args.input)
    selected_prompts = set(args.prompts)
    files = sorted(p for prompt in selected_prompts
               for p in args.annotations_root.glob(f'*/{prompt}/annotations.json')
               if p.is_file() and p.name == 'annotations.json'
               and p.parent.name in selected_prompts
               and p.resolve() != args.input.resolve()
               and not args.output_dir.resolve() in p.resolve().parents)
    # Index candidates by essay_id across every trait for the selected prompt folders.
    by_id = defaultdict(list)
    bad_files = []
    indexed = 0
    for path in files:
        try:
            records = load_records(path)
        except (ValueError, OSError) as exc:
            bad_files.append({'file': str(path), 'error': str(exc)})
            continue
        for record in records:
            eid = normalized_id(record.get('essay_id'))
            if eid and isinstance(record.get('sentences'), list):
                by_id[eid].append((path, record))
                indexed += 1

    segmented, unmatched, audit = [], [], []
    counts = Counter()
    for essay in originals:
        eid = normalized_id(essay.get('essay_id'))
        target_text = get_text(essay)
        matches = by_id.get(eid, [])
        possibilities = []
        errors = Counter()
        for path, ann in matches:
            # Exact text check prevents borrowing offsets from edited/damaged texts.
            if not isinstance(target_text, str) or get_text(ann) != target_text:
                errors['essay_text_mismatch'] += 1
                continue
            boundaries, error = clean_segmentation(ann, target_text)
            if error:
                errors[error] += 1
                continue
            # Prefer same prompt where available, then canonical path order.
            same_prompt = str(ann.get('prompt_id')) == str(essay.get('prompt_id'))
            possibilities.append((not same_prompt, str(path), boundaries, ann))

        if possibilities:
            possibilities.sort(key=lambda x: (x[0], x[1]))
            _, path, boundaries, source = possibilities[0]
            # Preserve all original fields; add only segmentation, no evidence labels.
            output = dict(essay)
            output['sentences'] = boundaries
            output['annotation_status'] = 'SEGMENTED_NOT_ANNOTATED'
            segmented.append(output)
            counts['reused'] += 1
            distinct = len({tuple((s['start_char'], s['end_char']) for s in p[2])
                            for p in possibilities})
            audit.append({'essay_id': essay.get('essay_id'), 'status': 'reused',
                          'source_file': path, 'source_trait': source.get('trait'),
                          'source_prompt_id': source.get('prompt_id'),
                          'sentence_count': len(boundaries),
                          'valid_candidate_count': len(possibilities),
                          'different_valid_segmentations': distinct})
            if distinct > 1:
                counts['conflicting_valid_boundaries'] += 1
        else:
            unmatched.append(essay.copy())  # EXACT same schema/value as input.
            reason = ('no_matching_essay_id' if not matches else
                      'no_valid_exact_text_segmentation')
            counts[reason] += 1
            audit.append({'essay_id': essay.get('essay_id'), 'status': 'needs_llm',
                          'reason': reason, 'candidate_count': len(matches),
                          'rejections': dict(errors)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'essays_with_segmentations.json', segmented)
    write_json(args.output_dir / 'essays_needing_llm_segmentation.json', unmatched)
    write_json(args.output_dir / 'segmentation_audit.json', audit)
    write_json(args.output_dir / 'scan_summary.json', {
        'selected_prompts': sorted(selected_prompts),
        'input_essays': len(originals), 'annotation_json_files_scanned': len(files),
        'annotation_records_indexed': indexed, 'reused': len(segmented),
        'need_llm': len(unmatched), 'counts': dict(counts),
        'unreadable_annotation_files': bad_files
    })
    print(f'Essays: {len(originals)} | reused: {len(segmented)} | need LLM: {len(unmatched)}')
    print(f'Outputs: {args.output_dir.resolve()}')
    if bad_files:
        print(f'Warning: {len(bad_files)} files skipped; see scan_summary.json')


if __name__ == '__main__':
    main()

# python3 reuse_sentence_segmentations.py \
#   --input ../PAES_processed_data/annotation_set/CONT/P2.json \
#   --annotations-root ../sentence_annotation \
#   --prompts P2 \
#   --output-dir segmentation_outputs
