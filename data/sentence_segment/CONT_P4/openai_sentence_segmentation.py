#!/usr/bin/env python3
"""Sentence segmentation only, using the OpenAI Responses API (direct and Batch).
One request per essay. Original metadata is preserved; offsets are computed locally.
Install: pip install -U openai; set OPENAI_API_KEY for API modes.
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

def task_config(args):
    return {"task": "sentence_segmentation_v1"}


def check_config(saved, args):
    if saved.get("task_config") != task_config(args):
        raise ValueError("Wrong task configuration; use a fresh segmentation workdir")


SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"sentences": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"sentence_id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["sentence_id", "text"]}}},
    "required": ["sentences"]
}
RESPONSE_FORMAT = {"type": "json_schema", "name": "sentence_segmentation_v1", "strict": True, "schema": SCHEMA}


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
        raise ValueError("LLM returned no sentence segments")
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
    if not isinstance(essays, list):
        raise ValueError("Input must be a JSON array")
    ids = set()
    prepared = []
    import re
    for essay in essays:
        if not isinstance(essay, dict):
            raise ValueError("Each array element must be an object")
        eid = essay.get("essay_id")
        if eid is None or not re.fullmatch(r"[A-Za-z0-9_-]+", str(eid)) or str(eid) in ids:
            raise ValueError(f"Missing, unsafe or duplicate essay_id: {eid}")
        ids.add(str(eid))
        text = essay.get("essay_text", essay.get("essay"))
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"essay {eid}: missing essay text")
        if essay.get("essay") is not None and essay["essay"] != text:
            raise ValueError(f"essay {eid}: essay_text and essay differ")
        if "sentences" in essay and essay["sentences"]:
            raise ValueError(f"essay {eid}: already has sentences; supply unsegmented essays")
        prepared.append({"raw": essay, "text": text})
    return prepared


def prompt_messages(item, master_text):
    # Keep essay text separate from instructions, with no trait or score metadata.
    return [{"role": "system", "content": master_text},
            {"role": "user", "content": json.dumps({"essay_id": item["raw"]["essay_id"],
                "essay_text": item["text"]}, ensure_ascii=False)}]


def parse_part(payload, essay_text):
    if not isinstance(payload, dict) or not isinstance(payload.get("sentences"), list):
        raise ValueError("Output missing sentences list")
    for sent in payload["sentences"]:
        if not isinstance(sent, dict) or not {"sentence_id", "text"} <= sent.keys():
            raise ValueError("Invalid sentence object")
    align_sentences(essay_text, payload["sentences"], recover=True)
    return payload


def finalize(item, part):
    new = copy.deepcopy(item["raw"])
    new["annotation_status"] = "SEGMENTED_NOT_ANNOTATED"
    new["sentences"] = align_sentences(item["text"], part["sentences"], recover=False)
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
    expected = copy.deepcopy(item["raw"])
    expected["annotation_status"] = "SEGMENTED_NOT_ANNOTATED"
    aligned = align_sentences(item["text"], copy.deepcopy(obj["sentences"]), recover=False)
    expected["sentences"] = aligned
    if obj != expected:
        raise ValueError("Checkpoint metadata, offsets or sentence fields differ from expected output")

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
                try:
                    validate_final(load_json(finalpath), item)
                except Exception as exc:
                    print(f"essay {eid}: invalid checkpoint: {exc}; reprocessing", file=sys.stderr)
                    finalpath.unlink()
                else:
                    failures.pop(eid, None)
                    print(f"essay {eid}: already completed")
                    continue
            part = None
            if partpath.exists():
                try:
                    part = parse_part(load_json(partpath), item["text"])
                except Exception:
                    partpath.unlink()
            if part is None:
                part = annotate_direct(client, item, master, args)
                atomic_json(partpath, part)
            final = finalize(item, part)
            validate_final(final, item)
            atomic_json(finalpath, final)
            failures.pop(eid, None)
            print(f"essay {eid}: saved {len(final['sentences'])} sentence segments")
        except Exception as exc:
            failures[eid] = {"category": "direct_failure", "reason": str(exc)}
            print(f"essay {eid}: SKIPPED after validation failure: {exc}", file=sys.stderr)
        finally:
            atomic_json(failures_path, failures)
    successful = assemble(args, items, state, failures)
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
            cid = f"seg-{eid}"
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
                    # Never overwrite an already valid segmentation.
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
            failures.setdefault(eid, {"category": "missing_response", "reason": "No validated segmentation"})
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
    ap.add_argument("--input", help="Unsegmented essays JSON array (any prompt or trait)")
    ap.add_argument("--master", help="Segmentation master prompt text (instructions only)")
    ap.add_argument("--output", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--max-output-tokens", type=int, default=12000)
    ap.add_argument("--validation-retries", type=int, default=1, help="Legacy option; Direct mode makes exactly one validation retry")
    ap.add_argument("--limit", type=int, default=0, help="Direct mode: max number of essays to run")
    ap.add_argument("--batch-size", type=int, default=500, help="Max requests per Batch JSONL file")
    args = ap.parse_args()
    if args.workdir is None:
        if not args.input:
            ap.error("Provide --workdir for batch-status")
        args.workdir = str(Path(args.input).with_suffix("")) + "_segmentation_state"
    if args.output is None:
        args.output = str(Path(args.input).with_suffix("")) + "_segmented.json" if args.input else "segmented.json"
    state = Path(args.workdir)
    state.mkdir(parents=True, exist_ok=True)
    if args.mode == "batch-status":
        if not os.getenv("OPENAI_API_KEY"):
            ap.error("Set OPENAI_API_KEY first")
        batch_status(state)
        return
    if not args.input or not args.master:
        ap.error("--input and --master are required except for batch-status")
    if Path(args.output).resolve() in {Path(args.input).resolve(), Path(args.master).resolve()}:
        ap.error("Output must differ from input and master prompt")
    if args.max_output_tokens <= 0 or args.batch_size <= 0 or args.limit < 0:
        ap.error("Token/batch limits must be positive; --limit must be nonnegative")
    items = prepare_inputs(args.input, args)
    master = Path(args.master).read_text(encoding="utf-8")
    if not master.strip():
        ap.error("Master prompt must not be empty")
    if not items:
        atomic_json(args.output, [])
        print("No essays require segmentation; wrote empty output")
        return
    if args.mode != "batch-prepare" and not os.getenv("OPENAI_API_KEY"):
        ap.error("Set OPENAI_API_KEY first (API calls require a configured project/billing)")
    # Bind checkpoints to the exact task, dataset, master and model settings.
    identity = {"task_config": task_config(args),
                "source_hash": canonical_hash([i["raw"] for i in items]),
                "master_hash": hashlib.sha256(master.encode("utf-8")).hexdigest(),
                "model": args.model,
                "pipeline": "direct" if args.mode == "direct" else "batch"}
    identity.update(reasoning_effort=args.reasoning_effort, max_output_tokens=args.max_output_tokens)
    identity_path = state / "task_identity.json"
    if identity_path.exists():
        if load_json(identity_path) != identity:
            raise ValueError("Workdir belongs to another task or pipeline; choose a fresh workdir")
    else:
        if any(state.iterdir()):
            raise ValueError("Existing workdir has no segmentation task identity; choose a fresh workdir")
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

# python3 openai_sentence_segmentation.py \
#   --mode direct \
#   --input P4_balanced_70.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P4_70_segmented.json \
#   --workdir luna_direct_P4_segmentation \
#   --model gpt-6-luna \
#   --reasoning-effort low \
#   --max-output-tokens 18000 \
#   --limit 100

# python3 openai_sentence_segmentation.py \
#   --mode batch-prepare \
#   --input P4.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P4_segmented.json \
#   --workdir luna_batch_P4_segmentation \
#   --model gpt-6-luna \
#   --batch-size 500 \
#   --reasoning-effort low \
#   --max-output-tokens 15000

# python3 openai_sentence_segmentation.py \
#   --mode batch-submit \
#   --input P4.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P4_segmented.json \
#   --workdir luna_batch_P4_segmentation \
#   --model gpt-6-luna \
#   --batch-size 500 \
#   --reasoning-effort low \
#   --max-output-tokens 15000

# python3 openai_sentence_segmentation.py \
#   --mode batch-collect \
#   --input P4.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P4_segmented.json \
#   --workdir luna_batch_P4_segmentation \
#   --model gpt-6-luna \
#   --batch-size 500 \
#   --reasoning-effort low \
#   --max-output-tokens 15000

# python3 openai_sentence_segmentation.py \
#   --mode batch-retry \
#   --input P3.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P3_segmented.json \
#   --workdir luna_batch_P3_segmentation \
#   --model gpt-6-luna \
#   --batch-size 500 \
#   --reasoning-effort low \
#   --max-output-tokens 15000

# python3 openai_sentence_segmentation.py \
#   --mode direct \
#   --input luna_batch_P4_segmentation/failed_essays_non_annotated.json \
#   --master Sentence_Segmentation_Master_Prompt.txt \
#   --output P4_segmented_retry.json \
#   --workdir luna_direct_P4_segmentation_retry \
#   --model gpt-6.1-terra \
#   --reasoning-effort medium \
#   --max-output-tokens 15000

