#to seperate original annotation_org file for each prompt data file


import json
import argparse
from pathlib import Path
from collections import Counter


def load_essays(file_path):
    text = Path(file_path).read_text(encoding="utf-8").strip()

    # First try standard JSON
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Also support comma-separated JSON objects
        # without enclosing square brackets
        text = text.strip().rstrip(",")
        data = json.loads("[" + text + "]")

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        if "essays" in data and isinstance(data["essays"], list):
            return data["essays"]

        if "prompt_id" in data:
            return [data]

    raise ValueError("Unsupported JSON structure")


def split_by_prompt(input_file, output_dir):
    essays = load_essays(input_file)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_ids = [1, 7, 8]
    counts = Counter()

    for prompt_id in prompt_ids:
        selected = [
            essay for essay in essays
            if str(essay.get("prompt_id")) == str(prompt_id)
        ]

        output_file = output_dir / f"prompt_{prompt_id}.json"

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(selected, f, indent=2, ensure_ascii=False)

        counts[prompt_id] = len(selected)

        print(f"Prompt {prompt_id}: {len(selected)} essays")
        print(f"Saved to: {output_file}")

    print("\nTotal input essays:", len(essays))
    print("Total saved essays:", sum(counts.values()))

    unmatched = len(essays) - sum(counts.values())
    if unmatched:
        print(f"Warning: {unmatched} essays have other/missing prompt IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input JSON file"
    )

    parser.add_argument(
        "--output_dir",
        default="separated_prompts",
        help="Directory for output JSON files"
    )

    args = parser.parse_args()

    split_by_prompt(args.input, args.output_dir)

# python3 data_seperate.py \
#     --input org_annotation_v1.json \
#     --output_dir separated_prompts
