#!/usr/bin/env python3
"""P1 Organization evidence annotation with Groq GPT-OSS (direct or Batch API).

Outputs are AI drafts. They must be reviewed before use as verified evidence.
See --help. API usage incurs the provider's current applicable charges/limits.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from groq import Groq

MODEL = "openai/gpt-oss-120b"
RUBRICS = {
    "1": "Prompt 1; genre=Persuasive letter; trait=organization; score=1; direction=Awkward, fragmented organization; ideas are not self-contained.",
    "2": "Prompt 1; genre=Persuasive letter; trait=organization; score=2; direction=Little or no evidence of organization.",
    "3": "Prompt 1; genre=Persuasive letter; trait=organization; score=3; direction=Some organization. Letter form may be imperfect or absent; ideas may not be self-contained.",
    "4": "Prompt 1; genre=Persuasive letter; trait=organization; score=4; direction=Satisfactory organization with a basic introduction, body, and conclusion.",
    "5": "Prompt 1; genre=Persuasive letter; trait=organization; score=5; direction=Good organization and idea flow. Ideas are mostly self-contained. Appropriate letter-to-editor form.",
    "6": "Prompt 1; genre=Persuasive letter; trait=organization; score=6; direction=Well organized with clear idea flow. Each major idea is self-contained. Appropriate letter-to-editor form.",
}
SEMANTICS = (
    "Organization polarity independently identifies structural strength, weakness, mixed evidence or none. "
    "SUPPORT and COUNTER indicate diagnostic alignment or contradiction with the unchanged gold Organization rubric; "
    "CONTEXT and NEUTRAL are not binary supervision targets."
)
LABELS = {"SUPPORT", "COUNTER", "CONTEXT", "NEUTRAL"}
POLARITIES = {"POSITIVE", "NEGATIVE", "MIXED", "NONE"}
FEATURES = {
    "letter_opening", "recognizable_argument_sequence", "coherent_transition", "topic_continuity",
    "effective_section_closure", "basic_conclusion", "effective_conclusion", "underdeveloped_argument",
    "weak_progression", "uneven_section_development", "abrupt_topic_shift", "repetitive_development",
    "incomplete_idea_integration", "premature_conclusion", "weak_conclusion", "none"
}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "sentences": {
            "type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "sentence_id": {"type": "integer"},
                    "proposed_label": {"type": "string", "enum": sorted(LABELS)},
                    "organization_polarity": {"type": "string", "enum": sorted(POLARITIES)},
                    "organization_features": {"type": "array", "items": {"type": "string"}},
                    "rubric_component": {"type": ["string", "null"]},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["sentence_id", "proposed_label", "organization_polarity",
                             "organization_features", "rubric_component", "confidence", "reason"],
            }
        },
        "review_notes": {"type": "string"},
    },
    "required": ["sentences", "review_notes"],
}
RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "organization_p1_annotations", "strict": True, "schema": SCHEMA
}}
GENERATED_KEYS = {"sentences", "phrases", "annotation_granularity", "annotation_status",
                  "evidence_supervision_mask", "review_notes", "document_level_findings",
                  "evidence_relations", "rubric_alignment_audit"}


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def canonical_hash(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def segment(text):
    """Use pysbd to preserve exact offsets, with a coverage check."""
    import pysbd
    segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
    spans = segmenter.segment(text)
    result = []
    for span in spans:
        start, end = span.start, span.end
        # Trim whitespace from the span but do not change any original characters.
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end-1].isspace():
            end -= 1
        if start < end:
            result.append({"sentence_id": len(result), "text": text[start:end],
                           "start_char": start, "end_char": end})
    if not result:
        raise ValueError("Sentence segmentation returned no sentences")
    seen = [False] * len(text)
    for sent in result:
        a, b = sent["start_char"], sent["end_char"]
        assert text[a:b] == sent["text"]
        for k in range(a, b):
            if seen[k]:
                raise ValueError("Overlapping sentence spans")
            seen[k] = True
    if any(not seen[i] for i, char in enumerate(text) if not char.isspace()):
        raise ValueError("Sentence segmentation omitted non-whitespace characters")
    return result


def prepare_inputs(path):
    essays = load_json(path)
    if not isinstance(essays, list) or not essays:
        raise ValueError("Input must be a nonempty JSON array")
    ids = set()
    prepared = []
    for essay in essays:
        if not isinstance(essay, dict):
            raise ValueError("Each array element must be an object")
        eid = essay.get("essay_id")
        if eid is None or str(eid) in ids:
            raise ValueError(f"Missing/duplicate essay_id: {eid}")
        ids.add(str(eid))
        for field in ("prompt_id", "essay_set"):
            if field in essay and essay[field] is not None and int(essay[field]) != 1:
                raise ValueError(f"essay {eid}: {field} != 1")
        if "prompt_id" not in essay and "essay_set" not in essay:
            raise ValueError(f"essay {eid}: missing prompt identification")
        if essay.get("trait") not in (None, "organization"):
            raise ValueError(f"essay {eid}: not Organization")
        text = essay.get("essay_text")
        original = essay.get("essay")
        if text is None:
            text = original
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"essay {eid}: missing essay text")
        if original is not None and text != original:
            raise ValueError(f"essay {eid}: essay_text and essay differ")
        score = essay.get("gold_score", essay.get("organization"))
        if score is None or float(score) not in range(1, 7):
            raise ValueError(f"essay {eid}: missing or invalid P1 score")
        if essay.get("gold_score") is not None and essay.get("organization") is not None:
            if float(essay["gold_score"]) != float(essay["organization"]):
                raise ValueError(f"essay {eid}: gold_score and organization differ")
        if essay.get("gold_rubric_text"):
            # Differences in phrasing may be legitimate; do not overwrite.
            if f"score={int(float(score))};" not in essay["gold_rubric_text"]:
                raise ValueError(f"essay {eid}: rubric score inconsistent with gold score")
        if essay.get("rubric_levels"):
            levels = essay["rubric_levels"]
            if not all(str(k) in levels for k in range(1, 7)):
                raise ValueError(f"essay {eid}: incomplete rubric_levels")
        prepared.append({"raw": essay, "text": text, "score": int(float(score)),
                         "sentences": segment(text)})
    return prepared


def prompt_messages(item, master_text, target_sentences):
    """Keep the full essay in context, even when annotating only part of its sentences."""
    system = master_text + "\n\n" + (
        "API IMPLEMENTATION: Return ONLY a JSON object matching the supplied JSON schema. "
        "For each sentence_id requested, give proposed_label, organization_polarity, "
        "organization_features (array of concise feature names, ['none'] if no feature), "
        "rubric_component (or null), confidence and reason; include review_notes. "
        "The client copies exact sentence text and offsets into the final JSON. "
        "Do not output other dataset fields. Interpret the full essay, but annotate ONLY the "
        "requested sentence IDs. Do not assume the existing gold score implies a polarity. "
        "Judge structure independently before comparing to the gold-score rubric. "
        "CRITICAL LABEL DISTINCTION: proposed_label MUST be exactly one of SUPPORT, COUNTER, CONTEXT, NEUTRAL. "
        "NEGATIVE, POSITIVE, MIXED and NONE are ONLY valid for organization_polarity, NEVER proposed_label. "
        "For example, an organizational weakness can be proposed_label=SUPPORT and organization_polarity=NEGATIVE "
        "if it is diagnostic of a weak gold-score rubric. Do not confuse the two independent dimensions. "
        "All label decisions must comply with the master prompt, including the mandatory semantic review."
    )
    data = {
        "essay_text": item["text"],
        "all_sentences": [{"sentence_id": s["sentence_id"], "text": s["text"]} for s in item["sentences"]],
        "target_sentence_ids": [s["sentence_id"] for s in target_sentences],
        "gold_score_for_alignment_only": item["score"],
        "rubric_levels": item["raw"].get("rubric_levels") or RUBRICS,
        "gold_rubric_text": item["raw"].get("gold_rubric_text") or RUBRICS[str(item["score"])],
        "task": "Read the full essay; first identify organizational strengths and weaknesses without relying on the score, then annotate the requested sentences and assess gold-rubric alignment."
    }
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def chunks(item, chunk_size):
    sents = item["sentences"]
    if chunk_size <= 0:
        return [sents]
    return [sents[i:i + chunk_size] for i in range(0, len(sents), chunk_size)]


def request_body(item, master_text, targets, args):
    return {
        "model": args.model,
        "messages": prompt_messages(item, master_text, targets),
        "response_format": RESPONSE_FORMAT,
        "temperature": 0,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_tokens": args.max_completion_tokens,
    }


def parse_part(payload, target_ids):
    if not isinstance(payload, dict) or not isinstance(payload.get("sentences"), list):
        raise ValueError("Output missing sentences list")
    sents = payload["sentences"]
    ids = [s.get("sentence_id") for s in sents]
    if len(ids) != len(set(ids)) or set(ids) != set(target_ids):
        raise ValueError(f"Returned sentence IDs {ids} differ from expected {target_ids}")
    for s in sents:
        if s["proposed_label"] not in LABELS or s["organization_polarity"] not in POLARITIES:
            raise ValueError("Unknown label/polarity")
        if s["confidence"] not in {"high", "medium", "low"} or not s["reason"].strip():
            raise ValueError("Invalid confidence or empty explanation")
        feats = s["organization_features"]
        if not isinstance(feats, list) or not feats or not all(isinstance(x, str) and x.strip() for x in feats):
            raise ValueError("Invalid organization_features")
        # Feature names are open vocabulary: accept any nonempty string,
        # including model-generated terms not in the suggested FEATURES list.
        if s["organization_polarity"] == "MIXED" and len(feats) < 2:
            raise ValueError("MIXED requires at least two distinctive features")
        if s["organization_polarity"] == "NONE" and feats != ["none"]:
            raise ValueError("NONE polarity requires ['none'] feature")
        if s["proposed_label"] in {"SUPPORT", "COUNTER"} and not s["rubric_component"]:
            raise ValueError("SUPPORT/COUNTER must identify a rubric component")
    if not isinstance(payload.get("review_notes"), str):
        raise ValueError("Missing review_notes")
    return payload


def finalize(item, parts):
    raw = item["raw"]
    all_sents = []
    notes = []
    for part in parts:
        all_sents.extend(part["sentences"])
        if part["review_notes"].strip():
            notes.append(part["review_notes"].strip())
    by_id = {s["sentence_id"]: s for s in all_sents}
    if len(all_sents) != len(by_id) or set(by_id) != set(range(len(item["sentences"]))):
        raise ValueError("Missing or duplicated sentence outputs")
    new = {k: copy.deepcopy(v) for k, v in raw.items() if k not in GENERATED_KEYS}
    new["essay_text"] = item["text"]
    new["prompt_id"] = 1
    new["trait"] = "organization"
    new["gold_score"] = raw.get("gold_score", raw.get("organization"))
    new["genre"] = raw.get("genre") or "Persuasive letter to a local newspaper"
    new["gold_rubric_text"] = raw.get("gold_rubric_text") or RUBRICS[str(item["score"])]
    new["rubric_levels"] = raw.get("rubric_levels") or copy.deepcopy(RUBRICS)
    new["annotation_semantics"] = raw.get("annotation_semantics") or SEMANTICS
    new["annotation_granularity"] = ["sentence"]
    new["annotation_status"] = "AI_DRAFT_PENDING_HUMAN_REVIEW"
    new["evidence_supervision_mask"] = 0
    new["review_notes"] = " | ".join(dict.fromkeys(notes))
    annotated = []
    for source in item["sentences"]:
        s = by_id[source["sentence_id"]]
        feats = s["organization_features"]
        # Existing schema: single feature as string, genuine MIXED features as an array.
        feature_value = feats if len(feats) > 1 else feats[0]
        annotated.append({**source,
                          "proposed_label": s["proposed_label"],
                          "organization_polarity": s["organization_polarity"],
                          "organization_feature": feature_value,
                          "rubric_component": s["rubric_component"],
                          "confidence": s["confidence"],
                          "reason": s["reason"],
                          "verified_label": None,
                          "verified_polarity": None,
                          "review_status": "pending_human_review"})
    new["sentences"] = annotated
    # Original data columns must survive, including essay, target, other trait scores.
    for key, value in raw.items():
        if key not in GENERATED_KEYS and key not in {"prompt_id", "trait", "gold_score", "essay_text", "genre",
                                                     "gold_rubric_text", "rubric_levels", "annotation_semantics"}:
            if new.get(key) != value:
                raise ValueError(f"Original metadata changed: {key}")
    if len(annotated) != len(item["sentences"]):
        raise ValueError("Sentence count mismatch")
    for s in annotated:
        assert new["essay_text"][s["start_char"]:s["end_char"]] == s["text"]
    return new


def retry_call(client, body, tries=8):
    for attempt in range(tries):
        try:
            return client.chat.completions.create(**body)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            delay = min(300, (2 ** attempt) * 8 + random.uniform(0, 3))
            # Respect Retry-After from Groq if supplied.
            response = getattr(exc, "response", None)
            if response is not None:
                value = getattr(response, "headers", {}).get("retry-after")
                if value:
                    try:
                        delay = max(delay, float(value))
                    except ValueError:
                        pass
            print(f"API {status}; waiting {delay:.0f}s before retry", file=sys.stderr)
            time.sleep(delay)


def annotate_target_with_recovery(client, item, master_text, target, args):
    """Retry recoverable bad JSON generations; bisect oversized sentence groups.

    Keep each result as a normal part containing exactly the requested sentence IDs,
    so existing checkpointing and final assembly continue to work unchanged.
    """
    ids = [s["sentence_id"] for s in target]
    body = request_body(item, master_text, target, args)
    last_issue = "unknown failure"
    for attempt in range(args.validation_retries + 1):
        try:
            response = retry_call(client, body)
            if response.choices[0].finish_reason == "length":
                last_issue = "Completion truncated before valid JSON"
            else:
                try:
                    part = parse_part(json.loads(response.choices[0].message.content), ids)
                    if response.usage:
                        print(f"sentence ids {ids[0]}-{ids[-1]}: "
                              f"prompt={response.usage.prompt_tokens}, "
                              f"completion={response.usage.completion_tokens}")
                    return part
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    last_issue = str(exc)
        except Exception as exc:
            # Groq structured output may return HTTP 400 rather than a response
            # when generation reaches its limit or contains invalid enum labels.
            # Do not retry unrelated 400s (e.g. invalid parameters, billing).
            status = getattr(exc, "status_code", None)
            detail = str(exc)
            if status != 400 or not any(k in detail for k in
                                            ("json_validate_failed", "max completion tokens reached")):
                raise
            last_issue = "Groq could not produce valid structured JSON within completion budget"
        if attempt < args.validation_retries:
            print(f"sentence ids {ids[0]}-{ids[-1]}: {last_issue}; retrying",
                  file=sys.stderr)
    if len(target) > 1:
        midpoint = len(target) // 2
        print(f"sentence ids {ids[0]}-{ids[-1]}: {last_issue}; "
              f"splitting {len(target)} sentences into {midpoint} + {len(target)-midpoint}",
              file=sys.stderr)
        left = annotate_target_with_recovery(client, item, master_text, target[:midpoint], args)
        right = annotate_target_with_recovery(client, item, master_text, target[midpoint:], args)
        notes = " | ".join(dict.fromkeys(x.strip() for x in
                          (left["review_notes"], right["review_notes"]) if x.strip()))
        return {"sentences": left["sentences"] + right["sentences"], "review_notes": notes}
    raise RuntimeError(f"Cannot annotate sentence id {ids[0]}: {last_issue}. "
                       "Increase --max-completion-tokens or inspect the master prompt.")


def direct(args, items, master_text, state_dir):
    client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=240)
    count = 0
    for item in items:
        if args.limit and count >= args.limit:
            break
        eid = str(item["raw"]["essay_id"])
        target_path = state_dir / f"essay_{eid}.json"
        if target_path.exists():
            print(f"essay {eid}: already complete; skipping")
            count += 1
            continue
        parts = []
        for n, target in enumerate(chunks(item, args.chunk_size)):
            ids = [s["sentence_id"] for s in target]
            part_path = state_dir / f"part_{eid}_{n:03d}.json"
            if part_path.exists():
                part = parse_part(load_json(part_path), ids)
            else:
                part = annotate_target_with_recovery(client, item, master_text, target, args)
                atomic_json(part_path, part)
            parts.append(part)
        final = finalize(item, parts)
        atomic_json(target_path, final)
        count += 1
        print(f"Completed essay {eid}: {len(final['sentences'])} sentences")
    assemble(args, items, state_dir)


def assemble(args, items, state_dir):
    result = []
    for item in items:
        p = state_dir / f"essay_{item['raw']['essay_id']}.json"
        if p.exists():
            obj = load_json(p)
            if obj["essay_id"] != item["raw"]["essay_id"] or obj["essay_text"] != item["text"]:
                raise ValueError("Checkpoint does not match current input. Use new --workdir")
            result.append(obj)
    out = Path(args.output)
    if result:
        atomic_json(out, result)
    print(f"Output: {out} ({len(result)}/{len(items)} essays, "
          f"{sum(len(x['sentences']) for x in result)} sentences)")
    if len(result) < len(items):
        print("IMPORTANT: Output currently contains only completed essays; resume to finish the full set")


def make_batch(args, items, master_text, state_dir):
    """Produce <=batch_size requests per file so 10k essays need no manual splitting."""
    manifest = {}
    batch_files = []
    handle = None
    count = 0
    file_count = 0
    try:
        for item in items:
            eid = str(item["raw"]["essay_id"])
            for n, target in enumerate(chunks(item, args.chunk_size)):
                if handle is None or file_count >= args.batch_size:
                    if handle is not None:
                        handle.close()
                    path = state_dir / f"groq_batch_{len(batch_files)+1:04d}.jsonl"
                    batch_files.append(path)
                    handle = path.open("w", encoding="utf-8")
                    file_count = 0
                cid = f"p1-{eid}-{n:03d}"
                manifest[cid] = {"essay_id": eid, "part": n,
                                 "target_ids": [s["sentence_id"] for s in target]}
                record = {"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                          "body": request_body(item, master_text, target, args)}
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                file_count += 1
                count += 1
    finally:
        if handle is not None:
            handle.close()
    atomic_json(state_dir / "manifest.json", {
        "input_hash": canonical_hash([i["raw"] for i in items]),
        "master_hash": hashlib.sha256(master_text.encode()).hexdigest(),
        "model": args.model, "chunk_size": args.chunk_size, "batch_size": args.batch_size,
        "files": [str(p) for p in batch_files], "requests": manifest
    })
    print(f"Prepared {count} requests for {len(items)} essays across {len(batch_files)} files")
    for path in batch_files:
        print(f" {path}: {path.stat().st_size/1024/1024:.2f} MiB")
    too_large = [str(p) for p in batch_files if p.stat().st_size > 95 * 1024 * 1024]
    if too_large:
        raise ValueError(f"File(s) exceed conservative 95MiB threshold: {too_large}. "
                         "Reduce --batch-size and repeat.")
    return batch_files


def submit_batch(args, batch_files, state_dir):
    client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=120)
    jobpath = state_dir / "batch_jobs.json"
    jobs = load_json(jobpath) if jobpath.exists() else []
    submitted_files = {j["path"] for j in jobs}
    for path in batch_files:
        if str(path) in submitted_files:
            print(f"Already submitted: {path}")
            continue
        with path.open("rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")
        job = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions",
                                    completion_window=args.completion_window)
        jobs.append({"path": str(path), "batch_id": job.id, "input_file_id": uploaded.id})
        atomic_json(jobpath, jobs)
        print(f"Submitted {path.name} => batch {job.id}")
    print(f"To collect: python {Path(__file__).name} --mode batch-collect "
          f"--input '{args.input}' --master '{args.master}' "
          f"--workdir '{state_dir}' --output '{args.output}' "
          f"--chunk-size {args.chunk_size}")


def collect_batch(args, items, state_dir):
    client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=180)
    jobs = load_json(state_dir / "batch_jobs.json")
    manifest = load_json(state_dir / "manifest.json")
    if manifest["input_hash"] != canonical_hash([i["raw"] for i in items]):
        raise ValueError("Batch was created from a different input JSON")
    if manifest["chunk_size"] != args.chunk_size:
        raise ValueError("Use the same --chunk-size as for batch-submit")
    parts_dir = state_dir / "batch_parts"
    parts_dir.mkdir(exist_ok=True)
    failures = []
    for jobinfo in jobs:
        job = client.batches.retrieve(jobinfo["batch_id"])
        print(f"Batch {job.id}: status={job.status}")
        if not job.output_file_id:
            print(" No outputs available for this batch yet")
            continue
        raw = client.files.content(job.output_file_id)
        raw_text = raw.text if isinstance(raw.text, str) else raw.content.decode("utf-8")
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            cid = record.get("custom_id")
            if cid not in manifest["requests"]:
                raise ValueError(f"Unexpected custom_id: {cid}")
            spec = manifest["requests"][cid]
            try:
                resp = record["response"]
                if not resp or resp.get("status_code") != 200:
                    raise ValueError(f"API response {resp}")
                body = resp["body"]
                choice = body["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ValueError("truncated output")
                part = parse_part(json.loads(choice["message"]["content"]), spec["target_ids"])
                atomic_json(parts_dir / f"{cid}.json", part)
            except Exception as exc:
                failures.append((cid, str(exc)))
        if job.error_file_id:
            print(f" Groq error_file_id={job.error_file_id}; inspect in console")
    for item in items:
        eid = str(item["raw"]["essay_id"])
        expected = [f"p1-{eid}-{n:03d}" for n in range(len(chunks(item, args.chunk_size)))]
        if all((parts_dir / f"{cid}.json").exists() for cid in expected):
            parts = [load_json(parts_dir / f"{cid}.json") for cid in expected]
            atomic_json(state_dir / f"essay_{eid}.json", finalize(item, parts))
    assemble(args, items, state_dir)
    if failures:
        print(f"WARNING: {len(failures)} failed response(s), first few: {failures[:5]}")
    print("For missing requests, create a new input JSON of remaining essays and submit another batch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["direct", "batch-prepare", "batch-submit", "batch-collect"], default="direct")
    parser.add_argument("--input", required=True, help="JSON array of unannotated P1 essays")
    parser.add_argument("--master", required=True, help="Original P1 Organization master prompt .txt")
    parser.add_argument("--output", default="organization_P1_batch_DRAFT.json")
    parser.add_argument("--workdir", default="groq_annotation_state", help="Checkpoints and Batch API metadata")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    parser.add_argument("--max-completion-tokens", type=int, default=16384)
    parser.add_argument("--chunk-size", type=int, default=0,
                        help="Sentence targets per API request; 0=whole essay, 4-8 for free tier/long essays")
    parser.add_argument("--limit", type=int, default=0, help="Direct mode: stop after N essay IDs for pilot")
    parser.add_argument("--validation-retries", type=int, default=2)
    parser.add_argument("--completion-window", default="24h", help="Groq Batch window, e.g. 24h")
    parser.add_argument("--batch-size", type=int, default=500, help="Requests per Groq Batch JSONL file")
    args = parser.parse_args()
    state = Path(args.workdir)
    state.mkdir(parents=True, exist_ok=True)
    items = prepare_inputs(args.input)
    master = Path(args.master).read_text(encoding="utf-8")
    if "Organization polarity" not in master or "Gold-rubric alignment" not in master:
        raise ValueError("Unexpected master prompt; use the attached P1 Organization master")
    if args.mode in {"direct", "batch-submit", "batch-collect"} and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY environment variable (never store it in code)")
    if args.mode == "direct":
        direct(args, items, master, state)
    elif args.mode in {"batch-prepare", "batch-submit"}:
        files = make_batch(args, items, master, state)
        if args.mode == "batch-submit":
            submit_batch(args, files, state)
    else:
        collect_batch(args, items, state)


if __name__ == "__main__":
    main()

# python3 groq_p1_organization_annotator.py \
#   --mode direct \
#   --input test_annotation.json \
#   --master P1_Organization_Master_Prompt.txt \
#   --output organization_P1_batch_DRAFT.json \
#   --limit 1 \
#   --chunk-size 4 \
#   --max-completion-tokens 1500 \
#   --reasoning-effort low