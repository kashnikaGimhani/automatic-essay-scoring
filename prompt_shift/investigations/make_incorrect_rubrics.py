#!/usr/bin/env python3
"""
Create a controlled "incorrect rubric" metadata file for the AES investigation.

Corruption strategy
-------------------
Only `cross_attention_score_texts` is modified.

For every prompt and trait, score-level meanings are reversed while the score
labels themselves stay fixed. Example for a 1-6 scale:

    score 1 <- semantic description originally attached to score 6
    score 2 <- semantic description originally attached to score 5
    score 3 <- semantic description originally attached to score 4
    score 4 <- semantic description originally attached to score 3
    score 5 <- semantic description originally attached to score 2
    score 6 <- semantic description originally attached to score 1

For 0-3:
    0 <- 3, 1 <- 2, 2 <- 1, 3 <- 0

This keeps prompt, genre, trait, score key, sources, score ranges, and all other
metadata unchanged. If the direction text contains an explicit phrase such as
"Resolved content score 6", that embedded score number is rewritten to the
target score so the corrupted rubric gives one internally consistent but wrong
semantic signal.

Usage:
    python make_incorrect_rubric_meta.py asap_prompt_meta_v4.json
or:
    python3 investigations/make_incorrect_rubrics.py investigations/asap_prompt_meta_v7.json \
        --output investigations/asap_prompt_meta_v7_incorrect_reversed.json
"""

import argparse
import copy
import json
import re
from pathlib import Path


def numeric_sort_key(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def split_direction(text):
    """Return (prefix_including_direction_equals, direction_body)."""
    marker = "direction="
    if marker not in text:
        return "", text
    left, right = text.split(marker, 1)
    return left + marker, right


def replace_embedded_score_reference(direction, source_score, target_score):
    """
    Rewrite explicit score references inside the borrowed semantic description.

    Examples:
      'Resolved content score 6. ...' -> 'Resolved content score 1. ...'
      'Overall score 12. ...'         -> 'Overall score 2. ...'

    This intentionally does NOT alter arbitrary numbers elsewhere in the text.
    """
    src = re.escape(str(source_score))
    tgt = str(target_score)

    # Covers "score 6", "score=6", and case variants.
    pattern = re.compile(rf"(\bscore\s*(?:=\s*)?){src}\b", flags=re.IGNORECASE)
    return pattern.sub(lambda m: m.group(1) + tgt, direction)


def corrupt_cross_attention_score_texts(data):
    out = copy.deepcopy(data)
    changes = []

    prompts = out.get("prompts", {})
    for prompt_id, pmeta in prompts.items():
        rubric = pmeta.get("cross_attention_score_texts")
        if not isinstance(rubric, dict):
            continue

        for trait, levels in rubric.items():
            if not isinstance(levels, dict) or len(levels) < 2:
                continue

            score_keys = sorted(levels.keys(), key=numeric_sort_key)
            original = copy.deepcopy(levels)

            # Reverse the semantic source level while keeping target score key fixed.
            for i, target_score in enumerate(score_keys):
                source_score = score_keys[-1 - i]

                target_text = str(original[target_score])
                source_text = str(original[source_score])

                target_prefix, _ = split_direction(target_text)
                _, source_direction = split_direction(source_text)

                # Preserve target prompt/genre/trait/score prefix exactly.
                # Borrow only the semantic direction from the opposite score.
                new_direction = replace_embedded_score_reference(
                    source_direction,
                    source_score=source_score,
                    target_score=target_score,
                )
                new_text = target_prefix + new_direction if target_prefix else new_direction

                levels[target_score] = new_text

                changes.append({
                    "prompt": str(prompt_id),
                    "trait": str(trait),
                    "target_score": str(target_score),
                    "semantic_source_score": str(source_score),
                    "changed": target_text != new_text,
                })

    # Add a non-model-facing provenance note so the experimental file is hard
    # to confuse with the correct metadata. Existing fields are not removed.
    out["experimental_corruption"] = {
        "type": "reversed_score_level_semantics",
        "field_modified": "cross_attention_score_texts",
        "description": (
            "Score-level semantic directions were reversed within each prompt-trait "
            "while score labels and all unrelated metadata were preserved."
        ),
    }

    return out, changes


def validate(original, corrupted, changes):
    # Ensure prompt set is unchanged.
    assert set(original.get("prompts", {})) == set(corrupted.get("prompts", {}))

    # Ensure all top-level prompt metadata except cross_attention_score_texts is unchanged.
    for pid, op in original.get("prompts", {}).items():
        cp = corrupted["prompts"][pid]
        op_other = {k: v for k, v in op.items() if k != "cross_attention_score_texts"}
        cp_other = {k: v for k, v in cp.items() if k != "cross_attention_score_texts"}
        assert op_other == cp_other, f"Unexpected non-rubric change in prompt {pid}"

        oca = op.get("cross_attention_score_texts", {})
        cca = cp.get("cross_attention_score_texts", {})
        assert set(oca) == set(cca), f"Trait keys changed in prompt {pid}"

        for trait, olevels in oca.items():
            clevels = cca[trait]
            assert list(olevels.keys()) == list(clevels.keys()), (
                f"Score keys/order changed for prompt {pid}, trait {trait}"
            )

    changed = sum(1 for x in changes if x["changed"])
    unchanged = len(changes) - changed
    return changed, unchanged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Original asap prompt metadata JSON")
    parser.add_argument(
        "--output",
        default="",
        help="Output path. Default: <input_stem>_incorrect_reversed.json",
    )
    parser.add_argument(
        "--report",
        default="",
        help="Optional JSON report path. Default: alongside output with _report suffix.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(
            input_path.stem + "_incorrect_reversed" + input_path.suffix
        )

    if args.report:
        report_path = Path(args.report)
    else:
        report_path = output_path.with_name(output_path.stem + "_report.json")

    with input_path.open("r", encoding="utf-8") as f:
        original = json.load(f)

    corrupted, changes = corrupt_cross_attention_score_texts(original)
    changed, unchanged = validate(original, corrupted, changes)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(corrupted, f, ensure_ascii=False, indent=2)
        f.write("\n")

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "corruption": "reversed_score_level_semantics",
        "field_modified": "cross_attention_score_texts",
        "score_entries_processed": len(changes),
        "score_entries_changed": changed,
        "score_entries_unchanged": unchanged,
        "note": (
            "Unchanged entries are expected for exact middle levels on odd-sized "
            "score scales, because reversing an ordinal scale leaves its midpoint fixed."
        ),
        "mapping": changes,
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Created: {output_path}")
    print(f"Validation report: {report_path}")
    print(f"Processed {len(changes)} score entries; changed {changed}; unchanged {unchanged}.")


if __name__ == "__main__":
    main()
