#!/usr/bin/env python3
"""GPT-6 Luna configurable prompt and trait: selective SUPPORT/CONTEXT evidence annotation.

Modes: direct, batch-prepare, batch-submit, batch-status, batch-collect, batch-retry.
The OpenAI Responses API is used for BOTH direct and Batch requests.
Outputs remain AI drafts pending human review. No API calls in batch-prepare.

Install: pip install -U openai
Set: export OPENAI_API_KEY='...'
"""
import argparse
import copy
import difflib
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

MODEL = "gpt-6-luna"

TRAITS = ("overall", "content", "organization", "word_choice", "sentence_fluency",
          "conventions", "prompt_adherence", "language", "narrativity", "style", "voice")
CONFIG_KEYS = ("prompt_id", "trait", "min_score", "max_score", "genre")


def task_config(args):
    return {key: getattr(args, key) for key in CONFIG_KEYS}


def check_config(saved, args):
    if saved.get("task_config") != task_config(args):
        raise ValueError("Task configuration differs or predates V6; use matching settings and a fresh V6 workdir")


def annotation_semantics(trait):
    return (f"SUPPORT marks diagnostic positive or negative {trait.replace('_', ' ')} "
            "evidence aligned with the gold score; CONTEXT marks sentences without distinct "
            "evidence for the selected trait and receives polarity NONE.")

LABELS = {"SUPPORT", "CONTEXT"}
POLARITIES = {"POSITIVE", "NEGATIVE", "NONE"}

# Shared sentence annotation schema required by compatible master prompts.
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "sentences": {
            "type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "sentence_id": {"type": "integer"},
                    "text": {"type": "string"},
                    "label": {"type": "string", "enum": sorted(LABELS)},
                    "polarity": {"type": "string", "enum": sorted(POLARITIES)},
                    "feature": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["sentence_id", "text", "label", "polarity", "feature", "reason"],
            }
        }
    },
    "required": ["sentences"],
}
RESPONSE_FORMAT = {"type": "json_schema", "name": "trait_selective_evidence_v1", "strict": True, "schema": SCHEMA}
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


def align_sentences(essay_text, sentences, recover=False):
    """Exact sequential offsets; conservatively repair model copying errors.

    Keep original outer whitespace when the model span matches at the source
    cursor. If an exact match fails, try a whitespace-only fix and then use a
    unique next-sentence anchor to recover the original substring. Reject
    ambiguous boundaries or substantial omissions; never fabricate essay text.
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
        if not isinstance(fragment, str) or not fragment.strip():
            raise ValueError(f"sentence {idx} has empty or whitespace-only text")

        # First preserve an exact source match, even if it has outer whitespace.
        start = cursor
        if essay_text.startswith(fragment, start):
            end = start + len(fragment)
        else:
            # Only skip original inter-sentence whitespace when the LLM did not
            # include it; do not globally strip the original sentence text.
            while start < len(essay_text) and essay_text[start].isspace():
                start += 1
            if essay_text.startswith(fragment, start):
                end = start + len(fragment)
            elif recover:
                original_model_text = fragment
                trimmed = fragment.strip()
                if trimmed != fragment and essay_text.startswith(trimmed, start):
                    fragment = trimmed
                    end = start + len(fragment)
                    entry.setdefault("validation_flags", []).append("trimmed_sentence_whitespace")
                    entry.setdefault("original_model_text", original_model_text)
                else:
                    # Identify a unique, literal start of the next LLM sentence.
                    # This avoids relying on the current LLM string length, which
                    # may differ from the original because of copying errors.
                    if idx + 1 < len(sentences):
                        next_entry = sentences[idx + 1]
                        next_text = next_entry.get("text") if isinstance(next_entry, dict) else None
                        if not isinstance(next_text, str) or len(next_text.strip()) < 6:
                            raise ValueError(f"sentence {idx}: no reliable next-sentence anchor")
                        anchor = next_text.strip()[:min(32, len(next_text.strip()))]
                        positions = []
                        pos = essay_text.find(anchor, start + 1)
                        while pos >= 0:
                            positions.append(pos)
                            pos = essay_text.find(anchor, pos + 1)
                        if len(positions) != 1:
                            raise ValueError(f"sentence {idx}: ambiguous or missing next-sentence anchor")
                        end = positions[0]
                        # Spaces immediately before next sentence are separators
                        # unless the model explicitly included them in its text.
                        while end > start and essay_text[end - 1].isspace() and not original_model_text.endswith(essay_text[end - 1]):
                            end -= 1
                    else:
                        end = len(essay_text)
                        if not original_model_text[-1:].isspace():
                            while end > start and essay_text[end - 1].isspace():
                                end -= 1
                    candidate = essay_text[start:end]
                    ratio = difflib.SequenceMatcher(None, trimmed, candidate.strip(), autojunk=False).ratio()
                    # A mismatch is only auto-corrected if the original span is
                    # recognizably the same sentence. Large omissions or shifted
                    # sentence boundaries remain errors and trigger one retry.
                    length_diff = abs(len(trimmed) - len(candidate.strip()))
                    if not candidate.strip() or ratio < 0.86 or length_diff > max(10, int(0.18 * max(len(trimmed), 1))):
                        raise ValueError(
                            f"sentence {idx} text differs too much at offset {start}; "
                            f"similarity={ratio:.2f}; model={original_model_text[:80]!r}; "
                            f"original={candidate[:80]!r}")
                    fragment = candidate
                    entry.setdefault("validation_flags", []).append("replaced_sentence_text_from_original")
                    entry.setdefault("original_model_text", original_model_text)
            else:
                excerpt = essay_text[start:start+80]
                raise ValueError(f"sentence {idx} text does not match essay at offset {start}; "
                                 f"original starts {excerpt!r}, response starts {fragment[:80]!r}")

        if essay_text[start:end] != fragment:
            raise ValueError(f"sentence {idx}: recovered text not an exact source substring")
        entry["text"] = fragment
        aligned.append({"sentence_id": idx, "text": fragment, "start_char": start, "end_char": end})
        cursor = end
    if essay_text[cursor:].strip():
        raise ValueError(f"LLM segmentation omitted text after offset {cursor}: {essay_text[cursor:cursor+90]!r}")
    return aligned

def prepare_inputs(path, args):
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
        prompt_fields = [field for field in ("prompt_id", "essay_set") if essay.get(field) is not None]
        if not prompt_fields:
            raise ValueError(f"essay {eid}: missing prompt identification")
        for field in prompt_fields:
            if isinstance(essay[field], bool) or float(essay[field]) != args.prompt_id:
                raise ValueError(f"essay {eid}: {field} != {args.prompt_id}")
        if essay.get("trait") not in (None, args.trait):
            raise ValueError(f"essay {eid}: trait does not match {args.trait}")
        text = essay.get("essay_text")
        original = essay.get("essay")
        if text is None:
            text = original
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"essay {eid}: missing essay text")
        if original is not None and text != original:
            raise ValueError(f"essay {eid}: essay_text and essay differ")
        trait_score = essay.get(args.trait)
        score = essay.get("gold_score")
        if score is None:
            score = trait_score
        # An unlabelled gold_score is ambiguous unless the selected trait agrees.
        if essay.get("trait") is None and trait_score is None:
            raise ValueError(f"essay {eid}: cannot identify gold_score as {args.trait}")
        if score is None or isinstance(score, bool) or float(score) not in range(args.min_score, args.max_score + 1):
            raise ValueError(f"essay {eid}: invalid {args.trait} score; expected integer {args.min_score}..{args.max_score}")
        if trait_score is not None and (isinstance(trait_score, bool) or float(score) != float(trait_score)):
            raise ValueError(f"essay {eid}: gold_score and {args.trait} differ")
        prepared.append({"raw": essay, "text": text, "score": int(float(score)), **task_config(args)})
    return prepared


def prompt_messages(item, master_text):
    """Populate the new master prompt's essay placeholders exactly once."""
    raw = item["raw"]
    # One-pass substitution prevents placeholders inside the essay from being expanded.
    import re
    values = {"essay_id": raw["essay_id"], "gold_score": item["score"],
              "essay_text": item["text"], "prompt_id": item["prompt_id"],
              "trait": item["trait"], "min_score": item["min_score"], "max_score": item["max_score"]}
    rendered = re.sub(r"\{(essay_id|gold_score|essay_text|prompt_id|trait|min_score|max_score)\}",
                      lambda match: str(values[match.group(1)]), master_text)
    # The master contains the task, full essay, and the requested JSON shape.
    # The schema enforces sentences-only output; source metadata is added by Python.
    return [{"role": "system", "content": rendered},
            {"role": "user", "content": "Annotate the supplied essay using the exact JSON output schema specified above. Return the sentences array only, without additional top-level keys."}]


def parse_part(payload, essay_text):
    if not isinstance(payload, dict) or not isinstance(payload.get("sentences"), list):
        raise ValueError("Output missing sentences list")
    sents = payload["sentences"]
    align_sentences(essay_text, sents, recover=True)
    for idx, sentence in enumerate(sents):
        if sentence.get("label") not in LABELS:
            raise ValueError(f"sentence {idx}: invalid label")
        if sentence.get("polarity") not in POLARITIES:
            raise ValueError(f"sentence {idx}: invalid polarity")
        if not isinstance(sentence.get("reason"), str) or not sentence["reason"].strip():
            raise ValueError(f"sentence {idx}: missing/invalid reason")
        if sentence["label"] == "SUPPORT":
            if sentence["polarity"] not in {"POSITIVE", "NEGATIVE"}:
                raise ValueError(f"sentence {idx}: SUPPORT requires POSITIVE or NEGATIVE")
            feature = sentence.get("feature")
            if not isinstance(feature, str) or feature.strip().lower() in {"", "none", "null", "n/a"}:
                flags = sentence.setdefault("validation_flags", [])
                if "missing_support_feature" not in flags:
                    flags.append("missing_support_feature")
                sentence["feature"] = "none"
        else:
            if sentence["polarity"] != "NONE":
                sentence.setdefault("original_model_polarity", sentence["polarity"])
                sentence["polarity"] = "NONE"
                flags = sentence.setdefault("validation_flags", [])
                if "corrected_context_polarity" not in flags:
                    flags.append("corrected_context_polarity")
            if sentence.get("feature") != "none":
                sentence["feature"] = "none"
    return payload

def finalize(item, part):
    raw = item["raw"]
    aligned = align_sentences(item["text"], part["sentences"])
    new = {k: copy.deepcopy(v) for k, v in raw.items()
           if k not in GENERATED_KEYS and k not in {"rubric_levels", "gold_rubric_text"}}
    new["essay_text"] = item["text"]
    new["prompt_id"] = item["prompt_id"]
    new["trait"] = item["trait"]
    new["gold_score"] = item["score"]
    new["genre"] = raw.get("genre") or item["genre"]
    new["annotation_semantics"] = annotation_semantics(item["trait"])
    new["annotation_granularity"] = ["sentence"]
    new["annotation_status"] = "AI_DRAFT_PENDING_HUMAN_REVIEW"
    new["evidence_supervision_mask"] = 0
    annotated = []
    for source, sentence in zip(aligned, part["sentences"]):
        annotated.append({**source,
                          "label": sentence["label"],
                          "polarity": sentence["polarity"],
                          "feature": sentence["feature"],
                          "reason": sentence["reason"],
                          "verified_label": None,
                          "verified_polarity": None,
                          "review_status": "pending_human_review",
                          **({"validation_flags": sentence["validation_flags"]} if sentence.get("validation_flags") else {}),
                          **({"original_model_text": sentence["original_model_text"]} if sentence.get("original_model_text") else {}),
                          **({"original_model_polarity": sentence["original_model_polarity"]} if "original_model_polarity" in sentence else {})})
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
    for attempt in range(2):
        try:
            response = retry_call(lambda: client.responses.create(**request_body(item, master, args)))
            part = parse_part(json.loads(extract_response_text(response.model_dump())), item["text"])
            if response.usage:
                print(f"essay {item['raw']['essay_id']}: input_tokens={response.usage.input_tokens}, "
                      f"output_tokens={response.usage.output_tokens}, sentences={len(part['sentences'])}")
            return part
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            if attempt == 1:
                raise RuntimeError(f"Essay {item['raw']['essay_id']} failed after one validation retry: {exc}") from exc
            print(f"essay {item['raw']['essay_id']}: invalid model response: {exc}; retrying", file=sys.stderr)
    raise RuntimeError("Unreachable")


def validate_final(obj, item):
    if str(obj.get("essay_id")) != str(item["raw"]["essay_id"]):
        raise ValueError("Essay ID does not match source")
    if obj.get("essay_text") != item["text"]:
        raise ValueError("Essay text does not match source")
    if obj.get("prompt_id") != item["prompt_id"] or obj.get("trait") != item["trait"]:
        raise ValueError("Prompt ID or trait does not match task")
    if obj.get("gold_score") != item["score"]:
        raise ValueError("Gold score does not match source")
    aligned = align_sentences(item["text"], obj["sentences"], recover=False)
    for actual, expected in zip(obj["sentences"], aligned):
        if any(actual.get(k) != expected[k] for k in ("start_char", "end_char", "text", "sentence_id")):
            raise ValueError("Incorrect checkpoint sentence offsets or text")
    for field, val in item["raw"].items():
        if field not in GENERATED_KEYS and field not in {
            "prompt_id", "trait", "gold_score", "essay_text", "genre",
            "gold_rubric_text", "rubric_levels", "annotation_semantics"
        } and obj.get(field) != val:
            raise ValueError(f"Source metadata changed in checkpoint: {field}")


def assemble(args, items, state, failures=None):
    result = []
    for item in items:
        eid = str(item["raw"]["essay_id"])
        path = state / f"essay_{eid}.json"
        if path.exists():
            try:
                obj = load_json(path)
                validate_final(obj, item)
                result.append(obj)
            except Exception as exc:
                if failures is not None:
                    failures[eid] = {"category": "final_validation", "reason": str(exc)}
                print(f"essay {eid}: invalid checkpoint: {exc}", file=sys.stderr)
    atomic_json(args.output, result)
    print(f"Output: {args.output} ({len(result)}/{len(items)} essays, "
          f"{sum(len(x['sentences']) for x in result)} sentences)")
    if len(result) != len(items):
        print("PARTIAL: only completed and validated essays are included in the output")
    return {str(x["essay_id"]) for x in result}


def direct(args, items, master, state):
    from openai import OpenAI
    client = OpenAI(timeout=300, max_retries=0)
    failures_path = state / "direct_failed_essays.json"
    failures = load_json(failures_path) if failures_path.exists() else {}
    for i, item in enumerate(items):
        if args.limit and i >= args.limit:
            break
        eid = str(item["raw"]["essay_id"])
        finalpath = state / f"essay_{eid}.json"
        partpath = state / f"part_{eid}_joint.json"
        try:
            if finalpath.exists():
                validate_final(load_json(finalpath), item)
                failures.pop(eid, None)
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
            failures.pop(eid, None)
            print(f"essay {eid}: saved {len(final['sentences'])} sentence annotations")
        except (RuntimeError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            failures[eid] = str(exc)
            print(f"essay {eid}: SKIPPED after validation failure: {exc}", file=sys.stderr)
        finally:
            atomic_json(failures_path, failures)
    successful = assemble(args, items, state)
    for eid in successful:
        failures.pop(eid, None)
    atomic_json(failures_path, failures)
    atomic_json(state / "failed_essays_non_annotated.json", [i["raw"] for i in items if str(i["raw"]["essay_id"]) in failures])
    if failures:
        print(f"WARNING: {len(failures)} essays skipped. Details: {failures_path}")

def batch_manifest(args, items, master, files, requests):
    return {
        "task_config": task_config(args),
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
        check_config(existing, args)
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
            cid = f"p{item['prompt_id']}-{item['trait']}-{eid}"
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
    check_config(manifest, args)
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
    retry_path = state / "retry" / "batch_jobs.json"
    jobs = load_json(path) + (load_json(retry_path) if retry_path.exists() else [])
    for job in jobs:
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


TERMINAL_BATCH_STATES = {"completed", "failed", "expired", "cancelled"}


def batch_collect(args, items, master, state):
    """Collect initial and retry jobs, preserving valid checkpoints and source order."""
    from openai import OpenAI
    manifest = check_manifest(state, items, master, args)
    client = OpenAI(timeout=180)
    by_id = {str(i["raw"]["essay_id"]): i for i in items}
    failures, pending, diagnostics = {}, set(), []
    attempted_retry = set()
    ready = True
    for attempt, folder in enumerate((state, state / "retry")):
        mp = folder / "manifest.json"
        if not mp.exists():
            continue
        mf = manifest if attempt == 0 else load_json(mp)
        if attempt:
            if any(mf.get(k) != manifest.get(k) for k in ("task_config", "master_hash", "model", "reasoning_effort", "max_output_tokens")):
                raise ValueError("Retry manifest settings differ from original")
            attempted_retry = {str(v["essay_id"]) for v in mf["requests"].values()}
        jp = folder / "batch_jobs.json"
        jobs = {str(Path(j["path"]).resolve()): j for j in load_json(jp)} if jp.exists() else {}
        for filename in mf["files"]:
            # Determine expected IDs per input file, including missing responses.
            expected = set()
            with open(filename, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        expected.add(json.loads(line)["custom_id"])
            ids = {cid: str(mf["requests"][cid]["essay_id"]) for cid in expected}
            job = jobs.get(str(Path(filename).resolve()))
            if not job:
                ready = False
                pending.update(ids.values())
                continue
            try:
                batch = client.batches.retrieve(job["batch_id"])
                print(f"Batch {batch.id}: {batch.status}")
                if batch.status not in TERMINAL_BATCH_STATES:
                    ready = False
                    pending.update(ids.values())
                    continue
                records = []
                for kind in ("output", "error"):
                    fid = getattr(batch, kind + "_file_id", None)
                    if not fid:
                        continue
                    path = folder / f"{batch.id}_{'errors' if kind == 'error' else 'output'}.jsonl"
                    if not path.exists():
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(download_text(client, fid), encoding="utf-8")
                        tmp.replace(path)
                    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                            if not isinstance(record, dict) or record.get("custom_id") not in expected:
                                raise ValueError("Unknown or missing custom_id")
                            records.append((kind, record))
                        except Exception as exc:
                            diagnostics.append({"batch_id": batch.id, "file": kind, "line": lineno, "reason": str(exc)})
            except Exception as exc:
                ready = False
                pending.update(ids.values())
                diagnostics.append({"batch_id": job["batch_id"], "reason": str(exc)})
                continue
            seen = set()
            for kind, record in records:
                cid = record["custom_id"]
                eid = ids[cid]
                seen.add(cid)
                item = by_id[eid]
                finalpath = state / f"essay_{eid}.json"
                category = "api_failure"
                try:
                    response = record.get("response")
                    if kind == "error" or not response or response.get("status_code") != 200:
                        raise ValueError(f"Request error: {record.get('error') or response}")
                    category = "response_validation"
                    if hashlib.sha256(item["text"].encode()).hexdigest() != mf["requests"][cid]["essay_hash"]:
                        raise ValueError("Batch essay hash mismatch")
                    part = parse_part(json.loads(extract_response_text(response["body"])), item["text"])
                    atomic_json(folder / "batch_parts" / f"{cid}.json", part)
                    category = "final_validation"
                    final = finalize(item, part)
                    validate_final(final, item)
                    # Never overwrite an already valid annotation.
                    valid_existing = False
                    if finalpath.exists():
                        try:
                            validate_final(load_json(finalpath), item)
                            valid_existing = True
                        except Exception:
                            pass
                    if not valid_existing:
                        atomic_json(finalpath, final)
                except Exception as exc:
                    failures[eid] = {"category": category, "reason": str(exc), "attempt": attempt + 1, "batch_id": batch.id}
            for cid in expected - seen:
                failures[ids[cid]] = {"category": "missing_response", "reason": f"No response in terminal batch ({batch.status})", "attempt": attempt + 1, "batch_id": batch.id}
    successful = assemble(args, items, state, failures)
    pending -= successful
    unresolved = set(by_id) - successful
    for eid in unresolved:
        if eid in pending:
            failures[eid] = {"category": "pending", "reason": "Batch not terminal, not submitted, or collection unavailable"}
        else:
            failures.setdefault(eid, {"category": "missing_response", "reason": "No validated annotation"})
    failures = {eid: failures[eid] for eid in sorted(unresolved)}
    for eid, detail in failures.items():
        detail["retry_attempted"] = eid in attempted_retry
    failed = unresolved - pending
    atomic_json(state / "failed_essays_non_annotated.json", [i["raw"] for i in items if str(i["raw"]["essay_id"]) in failed])
    atomic_json(state / "failed_responses.json", failures)
    report = {"total": len(items), "successful": len(successful), "failed": len(failed), "pending": len(pending),
              "collection_complete": ready, "retry_attempted_count": len(attempted_retry),
              "failures": failures, "collection_diagnostics": diagnostics}
    atomic_json(state / "batch_failure_report.json", report)
    print(f"Successful={len(successful)}, failed={len(failed)}, pending={len(pending)}")
    return report


def batch_retry(args, items, master, state):
    """One retry round, with a frozen subset and resumable submission manifest."""
    original = check_manifest(state, items, master, args)
    if any(original.get(k) != getattr(args, k) for k in ("reasoning_effort", "max_output_tokens")):
        raise ValueError("Retry must use original reasoning effort and max output tokens")
    folder = state / "retry"
    snapshot = folder / "retry_input.json"
    if snapshot.exists():
        retry_items = prepare_inputs(snapshot, args)
        by_id = {str(i["raw"]["essay_id"]): i["raw"] for i in items}
        if any(by_id.get(str(i["raw"]["essay_id"])) != i["raw"] for i in retry_items):
            raise ValueError("Retry snapshot does not match original input")
        # Existing jobs are skipped by batch_submit; no second retry round.
        batch_submit(args, retry_items, master, folder)
        return
    report = batch_collect(args, items, master, state)
    if not report["collection_complete"] or report["pending"]:
        raise ValueError("Original collection is not complete; retry only after all batches are terminal and collected")
    failed_ids = set(report["failures"])
    retry_items = [i for i in items if str(i["raw"]["essay_id"]) in failed_ids]
    if not retry_items:
        print("No failed essays to retry")
        return
    atomic_json(snapshot, [i["raw"] for i in retry_items])
    batch_submit(args, retry_items, master, folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="direct", choices=["direct", "batch-prepare", "batch-submit", "batch-status", "batch-collect", "batch-retry"])
    ap.add_argument("--input", help="Non-annotated essays JSON array for one prompt and trait")
    ap.add_argument("--master", help="Matching selective-evidence master prompt with essay placeholders")
    ap.add_argument("--prompt-id", type=int, choices=range(1, 9))
    ap.add_argument("--trait", choices=TRAITS)
    ap.add_argument("--min-score", type=int)
    ap.add_argument("--max-score", type=int)
    ap.add_argument("--genre", default=None, help="Optional genre fallback when missing in source")
    ap.add_argument("--output", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--max-output-tokens", type=int, default=12000)
    ap.add_argument("--validation-retries", type=int, default=1, help="Legacy option; Direct mode makes exactly one validation retry")
    ap.add_argument("--limit", type=int, default=0, help="Direct mode: max number of essays to run")
    ap.add_argument("--batch-size", type=int, default=500, help="Max requests per Batch JSONL file")
    args = ap.parse_args()
    if args.mode != "batch-status":
        if any(getattr(args, k) is None for k in ("prompt_id", "trait", "min_score", "max_score")):
            ap.error("--prompt-id, --trait, --min-score and --max-score are required except for batch-status")
        if args.min_score > args.max_score:
            ap.error("--min-score must not exceed --max-score")
    if args.workdir is None:
        if args.prompt_id is None or args.trait is None:
            ap.error("Provide --workdir or both --prompt-id and --trait for batch-status")
        args.workdir = f"openai_luna_P{args.prompt_id}_{args.trait}_state"
    if args.output is None:
        args.output = f"{args.trait}_P{args.prompt_id}_batch_DRAFT.json"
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
    items = prepare_inputs(args.input, args)
    master = Path(args.master).read_text(encoding="utf-8")
    if not all(token in master for token in ("{essay_id}", "{gold_score}", "{essay_text}")):
        ap.error("Master prompt must contain {essay_id}, {gold_score}, and {essay_text} placeholders")
    if args.mode != "batch-prepare" and not os.getenv("OPENAI_API_KEY"):
        ap.error("Set OPENAI_API_KEY first (API calls require a configured project/billing)")
    # Bind checkpoints to the exact task, dataset, master and model settings.
    identity = {"task_config": task_config(args),
                "source_hash": canonical_hash([i["raw"] for i in items]),
                "master_hash": hashlib.sha256(master.encode("utf-8")).hexdigest(),
                "model": args.model,
                "pipeline": "direct" if args.mode == "direct" else "batch"}
    if args.mode == "direct":
        identity.update(reasoning_effort=args.reasoning_effort, max_output_tokens=args.max_output_tokens)
    identity_path = state / "task_identity.json"
    if identity_path.exists():
        if load_json(identity_path) != identity:
            raise ValueError("Workdir belongs to another task or pipeline; choose a fresh workdir")
    else:
        if any(state.iterdir()):
            raise ValueError("Existing workdir has no V6 task identity; choose a fresh workdir")
        atomic_json(identity_path, identity)
    if args.mode == "direct":
        direct(args, items, master, state)
    elif args.mode == "batch-prepare":
        make_batch(args, items, master, state)
    elif args.mode == "batch-submit":
        batch_submit(args, items, master, state)
    elif args.mode == "batch-collect":
        batch_collect(args, items, master, state)
    elif args.mode == "batch-retry":
        batch_retry(args, items, master, state)


if __name__ == "__main__":
    main()

# python3 openai_gpt6_annotation_v6.py \
#   --mode direct \
#   --input train_non_annotated.json \
#   --master P2_Organization_Master_Prompt_V5.txt \
#   --prompt-id 2 \
#   --trait organization \
#   --min-score 1 \
#   --max-score 6 \
#   --output organization_P2_luna_DRAFT6.json \
#   --workdir luna_direct_P2_org \
#   --model gpt-6-luna \
#   --limit 200 \
#   --reasoning-effort low \
#   --max-output-tokens 14000

# python3 openai_gpt6_annotation_v6.py \
#   --mode batch-submit \
#   --input P1_content_non_annotated.json \
#   --master P1_Content_Master_Prompt_V1.txt \
#   --prompt-id 1 \
#   --trait content \
#   --min-score 1 \
#   --max-score 6 \
#   --output content_P1_luna_DRAFT.json \
#   --workdir luna_batch_P1_content \
#   --model gpt-6-luna \
#   --batch-size 500 \
#   --reasoning-effort low \
#   --max-output-tokens 14000



# python3 "openai_gpt6_annotation_v6.py" \
#   --mode batch-prepare \
#   --input P8.json \
#   --master "P8_Organization_Master_Prompt_V4.txt" \
#   --prompt-id 8 \
#   --trait organization \
#   --min-score 2 \
#   --max-score 12 \
#   --workdir luna_batch_P8_org \
#   --model gpt-6-luna \
#   --batch-size 250 \
#   --reasoning-effort low \
#   --max-output-tokens 18000

# python3 "openai_gpt6_annotation_v6.py" \
#   --mode batch-submit \
#   --input P8.json \
#   --master "P8_Organization_Master_Prompt_V4.txt" \
#   --prompt-id 8 \
#   --trait organization \
#   --min-score 2 \
#   --max-score 12 \
#   --workdir luna_batch_P8_org \
#   --model gpt-6-luna \
#   --batch-size 250 \
#   --reasoning-effort low \
#   --max-output-tokens 18000

# python3 openai_gpt6_annotation_new_prompt_v1.py \
#   --mode batch-status \
#   --workdir luna_batch_test

# python3 "openai_gpt6_annotation_v6.py" \
#   --mode batch-collect \
#   --input P8.json \
#   --master "P8_Organization_Master_Prompt_V4.txt" \
#   --prompt-id 8 \
#   --trait organization \
#   --min-score 2 \
#   --max-score 12 \
#   --workdir luna_batch_P8_org \
#   --model gpt-6-luna \
#   --batch-size 250 \
#   --reasoning-effort low \
#   --max-output-tokens 18000

# python3 "openai_gpt6_annotation_v6(1).py" \
#   --mode batch-retry \
#   --input test_annotation.json \
#   --master "P1_Organization_Master_Prompt_V1.txt" \
#   --prompt-id 1 \
#   --trait organization \
#   --min-score 1 \
#   --max-score 6 \
#   --output organization_P1_luna_DRAFT.json \
#   --workdir luna_batch_P1_org \
#   --model gpt-6-luna \
#   --batch-size 10 \
#   --reasoning-effort low \
#   --max-output-tokens 14000

# python3 "openai_gpt6_annotation_v6.py" \
#   --mode direct \
#   --input luna_direct_P8_org_retry/failed_essays_non_annotated.json \
#   --master P8_Organization_Master_Prompt_V4.txt \
#   --prompt-id 8 \
#   --trait organization \
#   --min-score 2 \
#   --max-score 12 \
#   --output organization_P8_direct_retry2.json \
#   --workdir luna_direct_P8_org_retry2 \
#   --model gpt-6.1-terra \
#   --reasoning-effort medium \
#   --max-output-tokens 18000