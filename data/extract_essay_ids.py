#!/usr/bin/env python3
"""Collect essay IDs from train/test annotation files under evidence_annotation/P*.

Usage:
    python extract_essay_ids.py --input-dir evidence_annotation
    python extract_essay_ids.py --input-dir evidence_annotation --output essay_ids.json

Produces a single JSON file grouped by prompt and train/test split, with an
additional combined (deduplicated) list for each prompt.
"""

import argparse
import json
from pathlib import Path


def extract_ids(data, source):
    """Handle JSON lists, single essay records, and common wrapper objects."""
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        if "essay_id" in data:
            records = [data]
        else:
            records = None
            for key in ("essays", "annotations", "records", "data", "items"):
                if isinstance(data.get(key), list):
                    records = data[key]
                    break
            if records is None:
                raise ValueError(f"{source}: cannot locate an essay-record list")
    else:
        raise ValueError(f"{source}: expected a JSON list or object")

    ids = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "essay_id" not in record:
            raise ValueError(f"{source}: record {index} has no essay_id")
        essay_id = record["essay_id"]
        if essay_id is None:
            raise ValueError(f"{source}: record {index} has a null essay_id")
        ids.append(essay_id)
    return list(dict.fromkeys(ids))  # preserve input order, remove duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("evidence_annotation"))
    parser.add_argument("--output", type=Path, default=Path("essay_ids_by_prompt.json"))
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    output = {}
    prompt_dirs = sorted(
        (p for p in args.input_dir.iterdir() if p.is_dir() and p.name.upper().startswith("P")),
        key=lambda p: (int(p.name[1:]) if p.name[1:].isdigit() else float("inf"), p.name),
    )
    if not prompt_dirs:
        parser.error(f"No P* prompt directories found in {args.input_dir}")

    for prompt_dir in prompt_dirs:
        split_ids = {}
        for split in ("train", "test"):
            file_path = prompt_dir / f"{split}_annotated.json"
            if not file_path.is_file():
                print(f"Warning: missing {file_path}; recording an empty list")
                split_ids[split] = []
                continue
            try:
                with file_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                split_ids[split] = extract_ids(data, file_path)
            except (ValueError, json.JSONDecodeError) as exc:
                raise SystemExit(f"Failed to read {file_path}: {exc}") from exc

        combined = list(dict.fromkeys(split_ids["train"] + split_ids["test"]))
        output[prompt_dir.name] = {
            "train": split_ids["train"],
            "test": split_ids["test"],
            "all": combined,
        }
        print(f"{prompt_dir.name}: train={len(split_ids['train'])}, "
              f"test={len(split_ids['test'])}, unique_total={len(combined)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

# python3 extract_essay_ids.py --input-dir evidence_annotation