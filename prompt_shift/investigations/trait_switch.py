#!/usr/bin/env python3
import json
import copy
import re
import argparse
from pathlib import Path

SWAP_MAPS = {
    "1": {
        "content": "organization",
        "organization": "word_choice",
        "word_choice": "sentence_fluency",
        "sentence_fluency": "conventions",
        "conventions": "content",
    },
    "2": {
        "content": "organization",
        "organization": "word_choice",
        "word_choice": "sentence_fluency",
        "sentence_fluency": "conventions",
        "conventions": "content",
    },
    "3": {
        "content": "prompt_adherence",
        "prompt_adherence": "language",
        "language": "narrativity",
        "narrativity": "content",
    },
    "4": {
        "content": "prompt_adherence",
        "prompt_adherence": "language",
        "language": "narrativity",
        "narrativity": "content",
    },
    "5": {
        "content": "prompt_adherence",
        "prompt_adherence": "language",
        "language": "narrativity",
        "narrativity": "content",
    },
    "6": {
        "content": "prompt_adherence",
        "prompt_adherence": "language",
        "language": "narrativity",
        "narrativity": "content",
    },
    "7": {
        "content": "organization",
        "organization": "style",
        "style": "conventions",
        "conventions": "content",
    },
    "8": {
        "content": "organization",
        "organization": "voice",
        "voice": "word_choice",
        "word_choice": "sentence_fluency",
        "sentence_fluency": "conventions",
        "conventions": "content",
    },
}

def split_direction(text):
    marker = "direction="
    if marker in text:
        left, right = text.split(marker, 1)
        return left + marker, right
    return "", text

def rewrite_embedded_trait(direction, source_trait, target_trait):
    # Avoid leaking the source trait in text such as:
    # "Resolved organization score 4..."
    source_forms = {source_trait, source_trait.replace("_", " ")}
    target_form = target_trait.replace("_", " ")
    for s in sorted(source_forms, key=len, reverse=True):
        direction = re.sub(
            rf"\bResolved\s+{re.escape(s)}\s+score\b",
            f"Resolved {target_form} score",
            direction,
            flags=re.IGNORECASE,
        )
    return direction

def make_switched(data):
    out = copy.deepcopy(data)
    changes = []

    for pid, mapping in SWAP_MAPS.items():
        original_ca = data["prompts"][pid]["cross_attention_score_texts"]
        switched_ca = out["prompts"][pid]["cross_attention_score_texts"]

        for target_trait, source_trait in mapping.items():
            target_levels = original_ca[target_trait]
            source_levels = original_ca[source_trait]

            if set(target_levels.keys()) != set(source_levels.keys()):
                raise ValueError(
                    f"Score-level mismatch in prompt {pid}: "
                    f"{target_trait} vs {source_trait}"
                )

            for score in target_levels:
                target_prefix, _ = split_direction(target_levels[score])
                _, source_direction = split_direction(source_levels[score])

                source_direction = rewrite_embedded_trait(
                    source_direction, source_trait, target_trait
                )

                switched_ca[target_trait][score] = (
                    target_prefix + source_direction
                    if target_prefix else source_direction
                )

                changes.append({
                    "prompt": pid,
                    "target_trait": target_trait,
                    "criterion_taken_from": source_trait,
                    "score": score,
                })

    # Keep overall untouched on every prompt.
    for pid in data["prompts"]:
        original = data["prompts"][pid].get("cross_attention_score_texts", {})
        switched = out["prompts"][pid].get("cross_attention_score_texts", {})
        if "overall" in original:
            assert switched["overall"] == original["overall"]

    out["experimental_corruption"] = {
        "type": "cyclic_trait_criterion_switch",
        "field_modified": "cross_attention_score_texts",
        "overall_changed": False,
        "principle": "same prompt + same score level + wrong trait criterion",
        "mapping_by_prompt": SWAP_MAPS,
    }

    return out, changes

def validate(original, switched):
    for pid in original["prompts"]:
        a = {
            k: v for k, v in original["prompts"][pid].items()
            if k != "cross_attention_score_texts"
        }
        b = {
            k: v for k, v in switched["prompts"][pid].items()
            if k != "cross_attention_score_texts"
        }
        assert a == b, f"Unexpected non-cross-attention change in prompt {pid}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json")
    parser.add_argument(
        "--output",
        default="asap_prompt_meta_v4_trait_switched.json"
    )
    args = parser.parse_args()

    src = Path(args.input_json)
    dst = Path(args.output)

    with src.open("r", encoding="utf-8") as f:
        data = json.load(f)

    switched, changes = make_switched(data)
    validate(data, switched)

    with dst.open("w", encoding="utf-8") as f:
        json.dump(switched, f, ensure_ascii=False, indent=2)
        f.write("\n")

    report_path = dst.with_name(dst.stem + "_report.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump({
            "output": dst.name,
            "entries_switched": len(changes),
            "overall_unchanged": True,
            "mapping_by_prompt": SWAP_MAPS,
            "changes": changes,
        }, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Created: {dst}")
    print(f"Report: {report_path}")
    print(f"Switched entries: {len(changes)}")

if __name__ == "__main__":
    main()


#python3 investigations/trait_switch.py "investigations/asap_prompt_meta_v4.json"