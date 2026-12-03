#!/usr/bin/env python3
"""Convert ASAP essay CSV files to JSON without changing essay text.

Examples:
  python3 convert_essay_csv_to_json.py --input asap_test_annotation_selected.csv
  python3 convert_essay_csv_to_json.py --input asap_training_selected.csv --annotation-ready
  python3 convert_essay_csv_to_json.py --input essays.csv --output essays.json --wrap-key essays

By default, outputs a JSON array of records retaining the original CSV columns.
With --annotation-ready, adds essay_text, gold_score, prompt_id, and trait
when absent, while retaining original source columns.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

INTEGER_FIELDS = {"essay_id", "essay_set", "prompt_id", "gold_score", "annotation_order", "overall"}
NUMERIC_FIELDS = {"organization", "content", "word_choice", "sentence_fluency", "conventions",
                  "prompt_adherence", "language", "narrativity", "style", "voice"}


def parse_value(column, value):
    if value == "":
        return None
    if column in INTEGER_FIELDS:
        try:
            number = float(value)
            return int(number) if math.isfinite(number) and number.is_integer() else value
        except (ValueError, OverflowError):
            return value
    if column in NUMERIC_FIELDS:
        try:
            number = float(value)
            if not math.isfinite(number):
                return None
            return int(number) if number.is_integer() else number
        except ValueError:
            return value
    # Preserve all free-text fields exactly, including essay and target.
    return value


def convert_row(row, annotation_ready=False):
    result = {k: parse_value(k, v) for k, v in row.items()}
    if annotation_ready:
        if result.get("essay_text") is None and result.get("essay") is not None:
            result["essay_text"] = result["essay"]
        if result.get("gold_score") is None and result.get("organization") is not None:
            result["gold_score"] = result["organization"]
        if result.get("prompt_id") is None and result.get("essay_set") is not None:
            result["prompt_id"] = result["essay_set"]
        if result.get("trait") is None:
            result["trait"] = "organization"
        if result.get("annotation_status") is None:
            result["annotation_status"] = "NOT_ANNOTATED"
    return result


def main():
    parser = argparse.ArgumentParser(description="Convert ASAP essay CSV to JSON.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input CSV path")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output JSON path (default: same stem)")
    parser.add_argument("--annotation-ready", action="store_true",
                        help="Add essay_text, gold_score, prompt_id, and trait if missing")
    parser.add_argument("--wrap-key", default=None,
                        help="Optional top-level object key, e.g. 'essays'; default is a JSON array")
    parser.add_argument("--indent", type=int, default=2)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input CSV does not exist: {args.input}")
    output = args.output or args.input.with_suffix('.json')
    with args.input.open('r', encoding='utf-8-sig', newline='') as infile:
        reader = csv.DictReader(infile)
        if not reader.fieldnames:
            parser.error('No header row found in the CSV.')
        if 'essay_id' not in reader.fieldnames:
            print('Warning: CSV does not contain essay_id; rows cannot be reliably matched by ID.')
        records = [convert_row(row, args.annotation_ready) for row in reader]
    payload = {args.wrap_key: records} if args.wrap_key else records
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as outfile:
        json.dump(payload, outfile, ensure_ascii=False, indent=args.indent, allow_nan=False)
        outfile.write('\n')
    print(f"Converted {len(records)} records: {args.input} -> {output}")
    if args.annotation_ready and records:
        print('Annotation fields available: essay_text, gold_score, prompt_id, trait')


if __name__ == '__main__':
    main()

# python3 convert_essay_csv_to_json.py \
#   --input P8/test_non_annotated.csv \
#   --output P8/test_non_annotated.json \
#   --annotation-ready
