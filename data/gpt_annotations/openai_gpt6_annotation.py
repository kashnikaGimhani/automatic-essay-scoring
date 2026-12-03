#!/usr/bin/env python3
"""GPT-6 Luna P1 Organization: joint LLM sentence segmentation + annotation.

Modes: direct, batch-prepare, batch-submit, batch-status, batch-collect.
The OpenAI Responses API is used for BOTH direct and Batch requests.
Outputs remain AI drafts pending human review. No API calls in batch-prepare.

Install: pip install -U openai
Set: export OPENAI_API_KEY='...'
"""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

MODEL = "gpt-6-luna"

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
                    "text": {"type": "string"},
                    "proposed_label": {"type": "string", "enum": sorted(LABELS)},
                    "organization_polarity": {"type": "string", "enum": sorted(POLARITIES)},
                    "organization_features": {"type": "array", "items": {"type": "string"}},
                    "rubric_component": {"type": ["string", "null"]},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["sentence_id", "text", "proposed_label", "organization_polarity",
                             "organization_features", "rubric_component", "confidence", "reason"],
            }
        },
        "review_notes": {"type": "string"},
    },
    "required": ["sentences", "review_notes"],
}
RESPONSE_FORMAT = {"type": "json_schema", "name": "organization_p1_joint_segmentation_annotations", "strict": True, "schema": SCHEMA}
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


def align_sentences(essay_text, sentences):
    """Validate exact, complete LLM segmentation; compute zero-based end-exclusive offsets.

    No fuzzy matching, normalized text, synthetic punctuation, or omitted characters.
    Only whitespace between adjacent sentence spans is ignored.
    """
    if not isinstance(sentences, list) or not sentences:
        raise ValueError("LLM returned no sentence annotations")
    cursor = 0
    aligned = []
    for idx, entry in enumerate(sentences):
        if not isinstance(entry, dict):
            raise ValueError(f"sentence {idx} is not an object")
        if type(entry.get("sentence_id")) is not int or entry["sentence_id"] != idx:
            raise ValueError(f"sentence IDs must be sequential 0..N-1 (at index {idx})")
        fragment = entry.get("text")
        if not isinstance(fragment, str) or not fragment or fragment != fragment.strip():
            raise ValueError(f"sentence {idx} must contain nonempty exact text without outer whitespace")
        while cursor < len(essay_text) and essay_text[cursor].isspace():
            cursor += 1
        end = cursor + len(fragment)
        if essay_text[cursor:end] != fragment:
            excerpt = essay_text[cursor:cursor+80]
            raise ValueError(f"sentence {idx} text does not match essay at offset {cursor}; original starts {excerpt!r}, response starts {fragment[:80]!r}")
        aligned.append({"sentence_id": idx, "text": fragment, "start_char": cursor, "end_char": end})
        cursor = end
    if essay_text[cursor:].strip():
        raise ValueError(f"LLM segmentation omitted text after offset {cursor}: {essay_text[cursor:cursor+90]!r}")
    return aligned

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
        prepared.append({"raw": essay, "text": text, "score": int(float(score))})
    return prepared


def prompt_messages(item, master_text):
    """One LLM request jointly segments and labels every sentence of an essay."""
    system = master_text + "\n\n" + (
        "API IMPLEMENTATION: In ONE response, identify every sentence boundary in the essay "
        "and annotate every resulting sentence. Return exactly the JSON schema with sentences "
        "and review_notes. Each sentence object MUST include sequential sentence_id starting at 0, "
        "and text copied EXACTLY from the original essay (no edits, added characters, "
        "removed punctuation, or paraphrases). You may trim only outer whitespace around "
        "each sentence. All original non-whitespace characters must occur exactly once and "
        "in original order across sentence texts. Do not invent missing punctuation. "
        "Choose sentence boundaries considering terminal punctuation (.!?), including "
        "malformed/unmatched quotes; do not fragment decimal numbers or abbreviations. "
        "For a run-on with no explicit punctuation, keep a single span unless a clear "
        "existing boundary is identifiable; do not manufacture sentence endings. "
        "Assign labels to your own segmented sentences while considering the whole essay. "
        "CRITICAL: proposed_label only SUPPORT, COUNTER, CONTEXT, NEUTRAL; "
        "organization_polarity only POSITIVE, NEGATIVE, MIXED, NONE. "
        "organization_features is an array of descriptive strings; [\"none\"] when polarity NONE. "
        "For MIXED include at least two genuinely distinct features. "
        "SUPPORT/COUNTER must identify a rubric_component. "
        "Do not provide offsets or original metadata: Python computes offsets and assembles output. "
        "Provide concise evidence-specific reasons; do not add unnecessary prose."
    )
    data = {
        "essay_text": item["text"],
        "gold_score_for_alignment_only": item["score"],
        "rubric_levels": item["raw"].get("rubric_levels") or RUBRICS,
        "gold_rubric_text": item["raw"].get("gold_rubric_text") or RUBRICS[str(item["score"])],
        "task": "Read the essay; segment it into exact, consecutive original-text sentences; annotate Organization for every sentence. Judge polarity before comparing to the gold rubric."
    }
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]

def parse_part(payload, essay_text):
    if not isinstance(payload, dict) or not isinstance(payload.get("sentences"), list):
        raise ValueError("Output missing sentences list")
    sents = payload["sentences"]
    # This validation is required *before* saving: offset validity alone is not
    # sufficient if the LLM has silently deleted or rewritten essay characters.
    align_sentences(essay_text, sents)
    for s in sents:
        if s.get("proposed_label") not in LABELS or s.get("organization_polarity") not in POLARITIES:
            raise ValueError("Unknown label/polarity")
        if s.get("confidence") not in {"high", "medium", "low"} or not isinstance(s.get("reason"), str) or not s["reason"].strip():
            raise ValueError("Invalid confidence or empty explanation")
        feats = s.get("organization_features")
        if not isinstance(feats, list) or not feats or not all(isinstance(x, str) and x.strip() for x in feats):
            raise ValueError("Invalid organization_features")
        if s["organization_polarity"] == "MIXED" and len(feats) < 2:
            raise ValueError("MIXED requires at least two distinctive features")
        if s["organization_polarity"] == "NONE" and feats != ["none"]:
            s["organization_features"] = ["none"]
        if s["proposed_label"] in {"SUPPORT", "COUNTER"} and not s.get("rubric_component"):
            raise ValueError("SUPPORT/COUNTER must identify a rubric component")
    if not isinstance(payload.get("review_notes"), str):
        raise ValueError("Missing review_notes")
    return payload

def finalize(item, part):
    raw = item["raw"]
    aligned = align_sentences(item["text"], part["sentences"])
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
    new["review_notes"] = part["review_notes"]
    annotated = []
    for source, s in zip(aligned, part["sentences"]):
        feats = s["organization_features"]
        annotated.append({**source,
                          "proposed_label": s["proposed_label"],
                          "organization_polarity": s["organization_polarity"],
                          "organization_feature": feats if len(feats) > 1 else feats[0],
                          "rubric_component": s["rubric_component"],
                          "confidence": s["confidence"],
                          "reason": s["reason"],
                          "verified_label": None,
                          "verified_polarity": None,
                          "review_status": "pending_human_review"})
    new["sentences"] = annotated
    for key, value in raw.items():
        if key not in GENERATED_KEYS and key not in {"prompt_id", "trait", "gold_score", "essay_text", "genre",
                                                     "gold_rubric_text", "rubric_levels", "annotation_semantics"}:
            if new.get(key) != value:
                raise ValueError(f"Original metadata changed: {key}")
    return new



def request_body(item, master_text, args):
    """Responses API request body, accepted by direct and /v1/responses Batch."""
    return {
        "model": args.model,
        "input": prompt_messages(item, master_text),
        "text": {"format": RESPONSE_FORMAT},
        "reasoning": {"effort": args.reasoning_effort},
        "max_output_tokens": args.max_output_tokens,
        "store": False,
    }


def extract_response_text(body):
    """Extract visible text from completed Responses output, ignoring reasoning blocks."""
    if body.get("status") != "completed":
        raise ValueError(f"Response status={body.get('status')}; incomplete_details={body.get('incomplete_details')}")
    texts = []
    for item in body.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "refusal":
                    raise ValueError("Model refused request")
    if not texts:
        raise ValueError("Response has no output_text content")
    return "".join(texts)


def retry_call(call, tries=6):
    for attempt in range(tries):
        try:
            return call()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status not in (408, 409, 429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            delay = min(90, (2 ** attempt) * 3 + random.uniform(0, 2))
            response = getattr(exc, "response", None)
            if response is not None:
                val = getattr(response, "headers", {}).get("retry-after")
                if val:
                    try:
                        delay = max(delay, float(val))
                    except ValueError:
                        pass
            print(f"API {status}, retrying after {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)


def annotate_direct(client, item, master, args):
    for attempt in range(args.validation_retries + 1):
        try:
            response = retry_call(lambda: client.responses.create(**request_body(item, master, args)))
            part = parse_part(json.loads(extract_response_text(response.model_dump())), item["text"])
            if response.usage:
                print(f"essay {item['raw']['essay_id']}: input_tokens={response.usage.input_tokens}, "
                      f"output_tokens={response.usage.output_tokens}, sentences={len(part['sentences'])}")
            return part
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if attempt == args.validation_retries:
                raise RuntimeError(f"Essay {item['raw']['essay_id']} failed after validation retries: {exc}") from exc
            print(f"essay {item['raw']['essay_id']}: invalid model response: {exc}; retrying", file=sys.stderr)
    raise RuntimeError("Unreachable")


def validate_final(obj, item):
    if str(obj.get("essay_id")) != str(item["raw"]["essay_id"]):
        raise ValueError("Essay ID does not match source")
    if obj.get("essay_text") != item["text"]:
        raise ValueError("Essay text does not match source")
    if obj.get("gold_score") != item["raw"].get("gold_score", item["raw"].get("organization")):
        raise ValueError("Gold score does not match source")
    text = item["text"]
    cursor = 0
    for idx, s in enumerate(obj["sentences"]):
        if s["sentence_id"] != idx:
            raise ValueError("Nonsequential sentence IDs in checkpoint")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if s["start_char"] != cursor or s["end_char"] != cursor + len(s["text"]):
            raise ValueError("Incorrect checkpoint sentence offsets")
        if text[s["start_char"]:s["end_char"]] != s["text"]:
            raise ValueError("Incorrect checkpoint sentence text")
        cursor = s["end_char"]
    if text[cursor:].strip():
        raise ValueError("Incomplete checkpoint sentence coverage")
    for field, val in item["raw"].items():
        if field not in GENERATED_KEYS and field not in {
            "prompt_id", "trait", "gold_score", "essay_text", "genre",
            "gold_rubric_text", "rubric_levels", "annotation_semantics"
        } and obj.get(field) != val:
            raise ValueError(f"Source metadata changed in checkpoint: {field}")


def assemble(args, items, state):
    result = []
    for item in items:
        path = state / f"essay_{item['raw']['essay_id']}.json"
        if path.exists():
            obj = load_json(path)
            validate_final(obj, item)
            result.append(obj)
    if result:
        atomic_json(args.output, result)
    print(f"Output: {args.output} ({len(result)}/{len(items)} essays, "
          f"{sum(len(x['sentences']) for x in result)} sentences)")
    if len(result) != len(items):
        print("PARTIAL: only completed and validated essays are included in the output")


def direct(args, items, master, state):
    from openai import OpenAI
    client = OpenAI(timeout=300, max_retries=0)
    for i, item in enumerate(items):
        if args.limit and i >= args.limit:
            break
        eid = str(item["raw"]["essay_id"])
        finalpath = state / f"essay_{eid}.json"
        partpath = state / f"part_{eid}_joint.json"
        if finalpath.exists():
            validate_final(load_json(finalpath), item)
            print(f"essay {eid}: already completed")
            continue
        if partpath.exists():
            part = parse_part(load_json(partpath), item["text"])
        else:
            part = annotate_direct(client, item, master, args)
            atomic_json(partpath, part)
        final = finalize(item, part)
        validate_final(final, item)
        atomic_json(finalpath, final)
        print(f"essay {eid}: saved {len(final['sentences'])} sentence annotations")
    assemble(args, items, state)


def batch_manifest(args, items, master, files, requests):
    return {
        "source_hash": canonical_hash([i["raw"] for i in items]),
        "master_hash": hashlib.sha256(master.encode("utf-8")).hexdigest(),
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_output_tokens": args.max_output_tokens,
        "files": [str(path.resolve()) for path in files],
        "requests": requests,
    }


def make_batch(args, items, master, state):
    manifest_path = state / "manifest.json"
    if manifest_path.exists():
        existing = load_json(manifest_path)
        if existing["source_hash"] != canonical_hash([i["raw"] for i in items]) or existing["master_hash"] != hashlib.sha256(master.encode()).hexdigest():
            raise ValueError("Workdir already has a manifest for different input/prompt; choose a fresh --workdir")
        if existing["model"] != args.model or existing["reasoning_effort"] != args.reasoning_effort or existing["max_output_tokens"] != args.max_output_tokens:
            raise ValueError("Existing manifest settings differ; use original settings or a new --workdir")
        files = [Path(f) for f in existing["files"]]
        if not all(f.exists() for f in files):
            raise ValueError("Existing manifest references missing JSONL files")
        print(f"Reusing existing manifest with {len(existing['requests'])} requests")
        return files
    files = []
    requests = {}
    handle = None
    count = 0
    size = 0
    # Leave room under Batch's 200 MB file limit. Use conservative 90 MB cap.
    try:
        for item in items:
            eid = str(item["raw"]["essay_id"])
            cid = f"p1-{eid}"
            if cid in requests:
                raise ValueError(f"Duplicate batch request {cid}")
            record = {"custom_id": cid, "method": "POST", "url": "/v1/responses",
                      "body": request_body(item, master, args)}
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            if len(line.encode("utf-8")) > 90 * 1024 * 1024:
                raise ValueError(f"Single essay {eid} request exceeds 90 MiB")
            if handle is None or count >= args.batch_size or size + len(line.encode("utf-8")) > 90 * 1024 * 1024:
                if handle:
                    handle.close()
                path = (state / f"openai_batch_{len(files)+1:04d}.jsonl").resolve()
                files.append(path)
                handle = path.open("w", encoding="utf-8")
                count, size = 0, 0
            handle.write(line)
            count += 1
            size += len(line.encode("utf-8"))
            requests[cid] = {"essay_id": eid, "essay_hash": hashlib.sha256(item["text"].encode()).hexdigest()}
    finally:
        if handle:
            handle.close()
    atomic_json(manifest_path, batch_manifest(args, items, master, files, requests))
    print(f"Prepared {len(requests)} requests in {len(files)} JSONL files")
    for f in files:
        print(f"  {f} ({f.stat().st_size / 1024 / 1024:.2f} MiB)")
    return files


def check_manifest(state, items, master, args):
    path = state / "manifest.json"
    if not path.exists():
        raise ValueError("No manifest; run batch-prepare or batch-submit first")
    manifest = load_json(path)
    if manifest["source_hash"] != canonical_hash([i["raw"] for i in items]):
        raise ValueError("Source JSON changed since Batch preparation")
    if manifest["master_hash"] != hashlib.sha256(master.encode()).hexdigest():
        raise ValueError("Master prompt changed since Batch preparation")
    if manifest["model"] != args.model:
        raise ValueError("Model differs from Batch preparation")
    return manifest


def batch_submit(args, items, master, state):
    from openai import OpenAI
    files = make_batch(args, items, master, state)
    client = OpenAI(timeout=180)
    jobpath = state / "batch_jobs.json"
    jobs = load_json(jobpath) if jobpath.exists() else []
    sent = {job["path"] for job in jobs}
    for f in files:
        if str(f) in sent:
            print(f"Already submitted: {f.name}")
            continue
        with f.open("rb") as handle:
            upload = client.files.create(file=handle, purpose="batch")
        batch = client.batches.create(input_file_id=upload.id,
                                      endpoint="/v1/responses", completion_window="24h")
        jobs.append({"path": str(f), "input_file_id": upload.id, "batch_id": batch.id})
        atomic_json(jobpath, jobs)
        print(f"Submitted {f.name}: {batch.id}")


def batch_status(state):
    from openai import OpenAI
    path = state / "batch_jobs.json"
    if not path.exists():
        raise ValueError("No batch jobs found; run --mode batch-submit first")
    client = OpenAI()
    for job in load_json(path):
        batch = client.batches.retrieve(job["batch_id"])
        counts = batch.request_counts
        print(f"{batch.id}: {batch.status}; "
              f"completed={getattr(counts, 'completed', 0)}, failed={getattr(counts, 'failed', 0)}, "
              f"total={getattr(counts, 'total', 0)}")


def download_text(client, file_id):
    obj = client.files.content(file_id)
    if hasattr(obj, "text") and isinstance(obj.text, str):
        return obj.text
    return obj.content.decode("utf-8")


def batch_collect(args, items, master, state):
    from openai import OpenAI
    manifest = check_manifest(state, items, master, args)
    jobpath = state / "batch_jobs.json"
    if not jobpath.exists():
        raise ValueError("No batch jobs available")
    client = OpenAI(timeout=180)
    by_id = {str(item["raw"]["essay_id"]): item for item in items}
    parts = state / "batch_parts"
    parts.mkdir(parents=True, exist_ok=True)
    failures = {}
    for job in load_json(jobpath):
        batch = client.batches.retrieve(job["batch_id"])
        print(f"Batch {batch.id}: {batch.status}")
        if not batch.output_file_id:
            continue
        # Save original response for reproducibility and offline re-collection.
        output_path = state / f"{batch.id}_output.jsonl"
        if not output_path.exists():
            output_path.write_text(download_text(client, batch.output_file_id), encoding="utf-8")
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            cid = record.get("custom_id")
            if cid not in manifest["requests"]:
                raise ValueError(f"Unexpected custom_id={cid}")
            spec = manifest["requests"][cid]
            item = by_id[spec["essay_id"]]
            if hashlib.sha256(item["text"].encode()).hexdigest() != spec["essay_hash"]:
                raise ValueError("Batch essay hash mismatch")
            try:
                response = record.get("response")
                if not response or response.get("status_code") != 200:
                    raise ValueError(f"Request error {record.get('error') or response}")
                part = parse_part(json.loads(extract_response_text(response["body"])), item["text"])
                atomic_json(parts / f"{cid}.json", part)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                failures[cid] = str(exc)
        if batch.error_file_id:
            errorpath = state / f"{batch.id}_errors.jsonl"
            if not errorpath.exists():
                errorpath.write_text(download_text(client, batch.error_file_id), encoding="utf-8")
    for item in items:
        eid = str(item["raw"]["essay_id"])
        path = parts / f"p1-{eid}.json"
        if path.exists():
            part = parse_part(load_json(path), item["text"])
            final = finalize(item, part)
            validate_final(final, item)
            atomic_json(state / f"essay_{eid}.json", final)
    assemble(args, items, state)
    if failures:
        atomic_json(state / "failed_responses.json", failures)
        print(f"WARNING: {len(failures)} invalid or failed responses. See {state / 'failed_responses.json'}")
    print("Any missing essays can be resubmitted using a new input file and separate workdir.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="direct", choices=["direct", "batch-prepare", "batch-submit", "batch-status", "batch-collect"])
    ap.add_argument("--input", help="Non-annotated P1 essays JSON array")
    ap.add_argument("--master", help="P1 joint-segmentation Organization master prompt text")
    ap.add_argument("--output", default="organization_P1_batch_DRAFT.json")
    ap.add_argument("--workdir", default="openai_luna_organization_state")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--max-output-tokens", type=int, default=12000)
    ap.add_argument("--validation-retries", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Direct mode: max number of essays to run")
    ap.add_argument("--batch-size", type=int, default=500, help="Max requests per Batch JSONL file")
    args = ap.parse_args()
    state = Path(args.workdir)
    state.mkdir(parents=True, exist_ok=True)
    if args.mode == "batch-status":
        if not os.getenv("OPENAI_API_KEY"):
            ap.error("Set OPENAI_API_KEY first")
        batch_status(state)
        return
    if not args.input or not args.master:
        ap.error("--input and --master are required except for batch-status")
    if args.max_output_tokens <= 0 or args.batch_size <= 0 or args.limit < 0:
        ap.error("Token/batch limits must be positive; --limit must be nonnegative")
    items = prepare_inputs(args.input)
    master = Path(args.master).read_text(encoding="utf-8")
    if "organization_polarity" not in master or "proposed_label" not in master:
        ap.error("Master prompt must define organization_polarity and proposed_label")
    if args.mode != "batch-prepare" and not os.getenv("OPENAI_API_KEY"):
        ap.error("Set OPENAI_API_KEY first (API calls require a configured project/billing)")
    if args.mode == "direct":
        direct(args, items, master, state)
    elif args.mode == "batch-prepare":
        make_batch(args, items, master, state)
    elif args.mode == "batch-submit":
        batch_submit(args, items, master, state)
    elif args.mode == "batch-collect":
        batch_collect(args, items, master, state)


if __name__ == "__main__":
    main()

# python3 openai_gpt6_annotation.py \
#   --mode direct \
#   --input test_annotation.json \
#   --master "P1_Organization_Master_Prompt_V1.txt" \
#   --output organization_P1_luna_DRAFT5.json \
#   --model gpt-6-luna \
#   --workdir luna_direct_test \
#   --limit 6 \
#   --reasoning-effort low \
#   --max-output-tokens 14000



# python3 openai_gpt6_annotation.py \
#   --mode batch-prepare \
#   --input test_annotation.json \
#   --master "P1_Organization_Master_Prompt_V3.txt" \
#   --workdir luna_batch_test \
#   --batch-size 10

# python3 openai_gpt6_annotation.py \
#   --mode batch-submit \
#   --input test_annotation.json \
#   --master "P1_Organization_Master_Prompt_V3.txt" \
#   --workdir luna_batch_test \
#   --batch-size 10

# python3 openai_gpt6_annotation.py \
#   --mode batch-status \
#   --workdir luna_batch_test

# python3 openai_gpt6_annotation.py \
#   --mode batch-collect \
#   --input test_annotation.json \
#   --master "P1_Organization_Master_Prompt(20261124-021931).txt" \
#   --workdir luna_batch_test \
#   --output organization_P1_luna_DRAFT.json